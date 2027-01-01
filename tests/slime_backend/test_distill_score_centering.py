"""Sampled OPD's complete loss on CPU, with only the Megatron batch adapters replaced."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import replace
from functools import partial
from itertools import product

import pytest

torch = pytest.importorskip("torch")

from reef.train.slime_backend.objectives.distill.objective import distill_loss
from reef.train.slime_backend.objectives.opd.algorithm import OpdAlgorithm, OpdSettings
from reef.train.slime_backend.objectives.opd.worker import opd_loss
from reef.train.slime_backend.objectives.score_centering import TOPK_INDICES_KEY, TOPK_LOG_PROBS_KEY
from reef.train.slime_backend.objectives.sdft.algorithm import SdftAlgorithm, SdftSettings
from reef.train.slime_backend.objectives.sdft.worker import sdft_loss
from reef.train.slime_backend.objectives.sdpo.algorithm import SdpoAlgorithm, SdpoSettings
from reef.train.slime_backend.objectives.sdpo.worker import sdpo_loss
from tests.support.distill_cpu import install_cpu_batch_adapters, student_and_teacher_rows
from tests.support.distill_worker_cpu import (
    RESPONSE_LENGTHS,
    SAMPLED_TOKENS,
    assert_same_loss,
    loss_and_gradient,
    top_k_loss_inputs,
)


def masked_sum(mask, values):
    return (mask * values).sum()


@pytest.fixture
def cpu_batch_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real loss and vocabulary math; replace GPU runtime batch extraction."""
    install_cpu_batch_adapters(monkeypatch)


@pytest.mark.property
@pytest.mark.parametrize("head_size", [3, 7])
@pytest.mark.parametrize(
    # A matching sampler has zero correction with and without importance sampling. For a shifted
    # sampler test every combination of the two clips, with both excluded and trained prefixes.
    ("matched", "cap", "advantage_clip", "skip"),
    [
        (True, 0.0, 0.0, 1),
        (True, 1.2, 0.5, 0),
        (False, 0.0, 0.0, 0),
        (False, 0.0, 0.5, 1),
        (False, 1.2, 0.0, 1),
        (False, 1.2, 0.5, 0),
    ],
)
def test_opd_loss_matches_full_vocabulary_centered_gradient(
    cpu_batch_adapters, cap: float, skip: int, head_size: int, matched: bool, advantage_clip: float
) -> None:
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(7, 7, generator=generator).requires_grad_()
    probabilities = logits.detach().softmax(-1)
    head_ids = probabilities.topk(head_size, dim=-1).indices
    if matched:
        sampler = probabilities.clone()
    elif head_size == 7:
        sampler = torch.randn(7, 7, generator=generator).softmax(-1)
    else:
        # The missing tail is proportional to p, so the head approximation
        # must agree with the independent full-vocabulary gradient below.
        in_head = torch.zeros_like(probabilities, dtype=torch.bool).scatter(-1, head_ids, True)
        tail = probabilities.masked_fill(in_head, 0)
        sampler = 0.2 * tail / tail.sum(-1, keepdim=True)
        head = torch.randn(7, head_size, generator=generator).softmax(-1) * 0.8
        sampler.scatter_(-1, head_ids, head)
    sampler_log_probs = sampler.log()
    teacher_log_probs = torch.randn(7, 7, generator=generator).log_softmax(-1).requires_grad_()
    teacher_head_ids = teacher_log_probs.detach().topk(2, dim=-1).indices
    sampled = torch.tensor([0, 3, 6, 2, 5, 1, 4])  # Includes tokens outside the recorded head.
    lengths = [3, 2, 2]
    masks = [torch.tensor([1.0, 0.0, 1.0]), torch.ones(2), torch.ones(2)]
    sample_weights = [1.5, 0.5, 0.0]
    batch = {
        "total_lengths": [length + 1 for length in lengths],
        "response_lengths": lengths,
        "unconcat_tokens": [torch.cat([torch.tensor([0]), tokens]) for tokens in sampled.split(lengths)],
        "loss_masks": masks,
        "distill_sample_weights": sample_weights,
        # The old-policy log-probabilities that the actor computes with the job's start weights.
        "log_probs": list(probabilities.log().gather(-1, sampled[:, None])[:, 0].split(lengths)),
        "rollout_log_probs": list(sampler_log_probs.gather(-1, sampled[:, None])[:, 0].split(lengths)),
        "distill_teacher_topk_ids": list(teacher_head_ids.split(lengths)),
        "distill_teacher_topk_log_probs": list(teacher_log_probs.gather(-1, teacher_head_ids).split(lengths)),
        "distill_teacher_sampled_log_probs": list(teacher_log_probs.gather(-1, sampled[:, None])[:, 0].split(lengths)),
        TOPK_INDICES_KEY: list(head_ids.split(lengths)),
        TOPK_LOG_PROBS_KEY: list(sampler_log_probs.gather(-1, head_ids).split(lengths)),
    }
    args = Namespace(
        score_centering=True,
        score_centering_top_k=head_size,
        score_centering_min_tail_mass=1e-6,
        calculate_per_token_loss=False,
    )
    SdftAlgorithm().apply_driver_options(
        args,
        SdftSettings(
            divergence="reverse",
            top_k=2,
            importance_sampling_cap=cap,
            importance_sampling_level="token",
            advantage_clip=advantage_clip,
            skip_response_tokens=skip,
        ),
    )
    reduce = get_sum_of_sample_mean(batch["total_lengths"], lengths, masks, None, False)
    loss, metrics = distill_loss(args, batch, logits, reduce)
    loss.backward()

    # Analytic score vectors, without the implementation's head or centering kernels.
    scores = torch.eye(7)[None, :, :] - probabilities[:, None, :]
    if cap == 0:
        weights = torch.ones_like(probabilities)
    else:
        weights = (probabilities / sampler).clamp(max=cap)
    rows = torch.arange(7)
    advantages = teacher_log_probs.detach()[rows, sampled] - probabilities.log()[rows, sampled]
    if advantage_clip > 0:
        advantages = advantages.clamp(min=-advantage_clip, max=advantage_clip)
    expected = -advantages[:, None] * (
        weights[rows, sampled, None] * scores[rows, sampled] - ((sampler * weights)[:, :, None] * scores).sum(1)
    )
    effective_masks = [mask.clone() for mask in masks]
    for mask in effective_masks:
        mask[:skip] = 0
    reduction_weights = torch.cat(
        [mask * weight / mask.sum().clamp_min(1) for mask, weight in zip(effective_masks, sample_weights, strict=True)]
    )
    torch.testing.assert_close(logits.grad, expected * reduction_weights[:, None], atol=2e-6, rtol=2e-5)
    assert not logits.grad[reduction_weights == 0].any()
    torch.testing.assert_close(logits.grad.sum(-1), torch.zeros(7), atol=2e-6, rtol=0)
    if cap > 0:
        metric_weights = torch.cat([mask / mask.sum().clamp_min(1) for mask in effective_masks])
        torch.testing.assert_close(metrics["distill_is_weight"], (weights[rows, sampled] * metric_weights).sum())
        disagreement = (probabilities.log() - sampler_log_probs).abs()[rows, sampled]
        torch.testing.assert_close(metrics["distill_log_prob_abs_diff"], (disagreement * metric_weights).sum())
    assert teacher_log_probs.grad is None
    assert torch.equal(batch["loss_masks"][0], torch.tensor([1.0, 0.0, 1.0]))
    assert "advantages" not in batch
    torch.testing.assert_close(metrics["loss"], loss.detach())

    if cap > 0:
        without_sampler = {key: value for key, value in batch.items() if key != "rollout_log_probs"}
        with pytest.raises(ValueError, match="requires the sampler's log-probabilities"):
            distill_loss(args, without_sampler, logits, reduce)
        mixed = {
            **without_sampler,
            "distill_sampler_present": [True, False, True],
            "distill_sampler_log_probs": batch["rollout_log_probs"],
        }
        with pytest.raises(ValueError, match="requires the sampler's log-probabilities"):
            distill_loss(args, mixed, logits, reduce)

    args.score_centering = False
    plain_loss, plain_metrics = distill_loss(args, batch, logits, reduce)
    torch.testing.assert_close(loss.detach(), plain_loss.detach() + metrics["score_centering_term"])
    assert "score_centering_term" not in plain_metrics
    if matched:
        torch.testing.assert_close(metrics["score_centering_term"], torch.zeros(()), atol=2e-6, rtol=0)
    else:
        assert abs(metrics["score_centering_term"].item()) > 1e-5


@pytest.mark.property
def test_per_token_distillation_reports_sample_and_sequence_weights_over_active_tokens(cpu_batch_adapters) -> None:
    args = Namespace(score_centering=False, calculate_per_token_loss=True)
    SdftAlgorithm().apply_driver_options(
        args,
        SdftSettings(divergence="reverse", top_k=1, importance_sampling_cap=4.0, importance_sampling_level="sequence"),
    )
    lengths = [2, 3]
    masks = [torch.tensor([0, 1]), torch.ones(3)]
    # The student assigns probability 1/2 to every token. The two sequences have ratios 2 and 1.
    sampler = [torch.full((2,), 0.25).log(), torch.full((3,), 0.5).log()]
    batch = {
        "total_lengths": [3, 4],
        "response_lengths": lengths,
        "unconcat_tokens": [torch.zeros(length + 1, dtype=torch.long) for length in lengths],
        "loss_masks": masks,
        "distill_sample_weights": [3.0, 0.5],
        "rollout_log_probs": sampler,
        "distill_teacher_topk_ids": [torch.zeros((length, 1), dtype=torch.long) for length in lengths],
        "distill_teacher_topk_log_probs": [row[:, None] for row in sampler],
        "distill_teacher_sampled_log_probs": sampler,
    }

    for mask in product((0, 1), repeat=sum(lengths)):
        masks = list(torch.tensor(mask).split(lengths))
        batch["loss_masks"] = masks
        logits = torch.zeros((5, 2), requires_grad=True)
        loss, metrics = distill_loss(args, batch, logits, partial(masked_sum, torch.cat(masks)))
        selected = [sum(mask[:2]), sum(mask[2:])]
        assert metrics["distill_is_weight"].item() == pytest.approx(2 * selected[0] + selected[1])
        assert metrics["distill_sample_weight"].item() == pytest.approx(3 * selected[0] + 0.5 * selected[1])
        loss.backward()
        assert torch.isfinite(logits.grad).all() and not logits.grad[torch.tensor(mask) == 0].any()


@pytest.mark.integration
def test_one_normalization_serves_masked_distillation_and_matches_the_closed_form_gradient(
    cpu_batch_adapters, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from reef.train.slime_backend.objectives.distill import objective as objective_module

    lse_calls = 0
    original_lse = objective_module.global_log_sum_exp

    def counting_lse(*args, **kwargs):
        nonlocal lse_calls
        lse_calls += 1
        return original_lse(*args, **kwargs)

    loss_module = sys.modules["slime.backends.megatron_utils.loss"]

    def forbid_log_probs(*_args, **_kwargs):
        raise AssertionError("get_log_probs_and_entropy must be skipped when sampled log-probs are reused")

    monkeypatch.setattr(objective_module, "global_log_sum_exp", counting_lse)
    monkeypatch.setattr(loss_module, "get_log_probs_and_entropy", forbid_log_probs)

    for shift in range(6):
        lse_calls = 0
        logits = torch.randn(4, 6, generator=torch.Generator().manual_seed(731), requires_grad=True)
        probs = logits.detach().softmax(-1)
        head_ids = probs.topk(3, dim=-1).indices
        sampled = torch.tensor([0, 1, 2, 3])
        lengths = [2, 2]
        masks = [torch.ones(2), torch.ones(2)]
        if shift:
            masks[0][1] = 0
        teacher = probs.log().roll(shift, -1)
        batch = {
            "total_lengths": [3, 3],
            "response_lengths": lengths,
            "unconcat_tokens": [torch.cat([torch.tensor([0]), t]) for t in sampled.split(lengths)],
            "loss_masks": masks,
            "distill_sample_weights": [1.0, 1.0],
            "rollout_log_probs": list(probs.log().gather(-1, sampled[:, None])[:, 0].split(lengths)),
            "distill_teacher_topk_ids": list(head_ids[:, :2].split(lengths)),
            "distill_teacher_topk_log_probs": list(teacher.gather(-1, head_ids[:, :2]).split(lengths)),
            "distill_teacher_sampled_log_probs": list(teacher.gather(-1, sampled[:, None])[:, 0].split(lengths)),
            TOPK_INDICES_KEY: list(head_ids.split(lengths)),
            TOPK_LOG_PROBS_KEY: list(probs.log().gather(-1, head_ids).split(lengths)),
        }
        args = Namespace(score_centering=True, score_centering_top_k=3, score_centering_min_tail_mass=1e-6)
        SdftAlgorithm().apply_driver_options(
            args,
            SdftSettings(
                divergence="reverse",
                top_k=2,
                importance_sampling_cap=1.5,
                importance_sampling_level="token",
            ),
        )
        mask = torch.cat(masks)
        loss, metrics = distill_loss(args, batch, logits, partial(masked_sum, mask))
        loss.backward()
        assert lse_calls == 1
        # The sampler is the trainer. Its centering correction and the log ratio to the sampler vanish.
        gap = (probs.log() - teacher)[torch.arange(4), sampled]
        expected = (gap * mask)[:, None] * (torch.eye(6)[sampled] - probs)
        torch.testing.assert_close(logits.grad, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(loss, (gap * mask).sum())
        assert abs(metrics["score_centering_term"].item()) < 1.0e-5


@pytest.mark.property
@pytest.mark.parametrize(
    ("algorithm", "loss", "defaults", "changes"),
    [
        (
            OpdAlgorithm(),
            opd_loss,
            OpdSettings(teacher_checkpoint="/models/teacher", top_k=3),
            [
                {"teacher": "self", "teacher_checkpoint": ""},
                {"divergence": "forward"},
                {"top_k": 0},
                {"top_k_distribution": "tail"},
            ],
        ),
        (
            SdpoAlgorithm(),
            sdpo_loss,
            SdpoSettings(top_k=3),
            [
                {"top_k": 0},
                {"top_k_source": "teacher"},
                {"top_k_distribution": "renormalized"},
                {"teacher": "separate", "teacher_checkpoint": "/models/teacher"},
            ],
        ),
        (
            SdftAlgorithm(),
            sdft_loss,
            SdftSettings(),
            [{"divergence": "reverse", "top_k": 2}, {"teacher": "separate", "teacher_checkpoint": "/models/teacher"}],
        ),
    ],
    ids=["opd", "sdpo", "sdft"],
)
def test_fallback_losses_match_shared_distillation_through_backward(
    cpu_batch_adapters, algorithm, loss, defaults, changes
):
    # Each option leaves the specialized method. Exercise the shared implementation on a
    # masked response, a weighted response, and both exact and sampled teacher distributions.
    student, teacher = student_and_teacher_rows(seed=7)
    for change in [*changes, {}]:
        settings = replace(defaults, **change)
        args, batch = top_k_loss_inputs(
            algorithm, replace(settings, top_k=settings.top_k or 2), sample_weights=[0.5, 1.5], rollout_log_probs=True
        )
        algorithm.apply_driver_options(args, settings)
        if settings.top_k == 0:
            batch["distill_teacher_log_probs"] = list(teacher.split(RESPONSE_LENGTHS))
        if not change:
            # Score centering is supported only for sampled reverse KL. The other methods
            # must propagate the shared loss's diagnostic, including on valid teacher data.
            args.score_centering = True
            args.score_centering_top_k = student.shape[-1]
            args.score_centering_min_tail_mass = 1e-6
            sampler = (student + 0.5 * student.sin()).log_softmax(-1)
            ids = sampler.argsort(-1, descending=True)
            batch[TOPK_INDICES_KEY] = list(ids.split(RESPONSE_LENGTHS))
            batch[TOPK_LOG_PROBS_KEY] = list(sampler.gather(-1, ids).split(RESPONSE_LENGTHS))
            batch["rollout_log_probs"] = list(
                sampler.gather(-1, SAMPLED_TOKENS[:, None])[:, 0].split(RESPONSE_LENGTHS)
            )
            if isinstance(defaults, (SdftSettings, SdpoSettings)):
                with pytest.raises(RuntimeError, match="requires sampled reverse KL"):
                    loss_and_gradient(loss, args, batch)
                continue
        expected = loss_and_gradient(distill_loss, args, batch)
        actual = loss_and_gradient(loss, args, batch)
        assert_same_loss(actual, expected)
        _, metrics, gradient = actual
        assert torch.isfinite(gradient).all() and gradient.any()
        assert not gradient[1].any()
        assert ("score_centering_term" in metrics) is (not change)
