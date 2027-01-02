"""The built-in ``tttd`` algorithm on Slime: its registration, its checks of Slime's arguments, and its worker
functions on CPU torch."""

from __future__ import annotations

import math
import sys
from argparse import Namespace
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling
from tests.support.trajectories import policy_trajectory

#: The built-in name of the TTT-Discover algorithm on Slime: each job's objective, and the workers' loss family.
TTTD = "tttd"


@pytest.mark.property
def test_tttd_requires_advantages_and_a_finite_positive_kl_coefficient() -> None:
    tttd = resolve_loss_family(TTTD)
    # Include the smallest positive float and large finite coefficients as well as the paper default.
    coefficients = [None, True, -math.inf, -0.1, 0.0, math.nextafter(0.0, 1.0), 0.1, 0.2, 1e100, math.inf, math.nan]
    for coefficient in coefficients:
        args = Namespace(compute_advantages_and_returns=True, kl_coef=coefficient)
        if type(coefficient) is float and 0 < coefficient < math.inf:
            tttd.validate_specific_args(args, "reef.recipe=tttd")
            args.compute_advantages_and_returns = False
            with pytest.raises(RuntimeError, match="advantage computation"):
                tttd.validate_specific_args(args, "reef.recipe=tttd")
        else:
            with pytest.raises(RuntimeError, match="kl-coef"):
                tttd.validate_specific_args(args, "reef.recipe=tttd")


@pytest.mark.property
def test_tttd_custom_loss_uses_rollout_log_probs_without_clipping(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.tttd.worker import tttd_loss

    module_name = "slime.backends.megatron_utils.loss"
    fake_loss_module = SimpleNamespace()
    fake_loss_module.get_log_probs_and_entropy = lambda logits, **_: (
        torch.empty(0),
        {"log_probs": [logits.reshape(-1)]},
    )
    fake_loss_module.get_rollout_top_p_logprob_kwargs = lambda *_: {}
    monkeypatch.setitem(sys.modules, module_name, fake_loss_module)

    ratios = [0.125, 1.0, 4.0, 32.0]
    advantages = [1.0, 2.0, -3.0, -0.5]
    for denominator, mask in product((1, 7, 128), product((0, 1), repeat=4)):
        expected = [-ratio * value * active for ratio, value, active in zip(ratios, advantages, mask, strict=True)]
        logits = torch.tensor([math.log(ratio) - 5 for ratio in ratios], requires_grad=True)
        batch = {
            "log_probs": [torch.full((4,), -5.0)],
            "advantages": [torch.tensor(advantages)],
            "unconcat_tokens": [torch.arange(5)],
            "total_lengths": [5],
            "response_lengths": [4],
            "loss_masks": [torch.tensor(mask)],
            "step_global_batch_size": denominator,
        }
        loss, metrics = tttd_loss(Namespace(use_rollout_logprobs=False), batch, logits, torch.mean)
        assert loss.item() / denominator == pytest.approx(sum(expected))
        assert metrics["importance_ratio"].item() == pytest.approx(sum(ratios) / len(ratios))
        loss.backward()
        assert (logits.grad / denominator).tolist() == pytest.approx(expected)


@pytest.mark.property
@settings(deadline=None)
@given(
    st.lists(
        st.tuples(
            st.integers(-20, 20),
            st.lists(
                st.tuples(st.integers(0, 1), *[st.integers(-80, -1)] * 3).map(tuple), min_size=1, max_size=6
            ).filter(lambda tokens: any(token[0] for token in tokens)),
        ),
        min_size=1,
        max_size=4,
    )
)
@example([(10, [(1, -5, -5, -5), (0, -5, -5, -5), (1, -5, -5, -5)])])  # a tool result between two replies
def test_tttd_trains_exactly_the_sampled_tokens_alike_on_both_backends(rows) -> None:
    """Each row is an advantage and its response tokens: the mask, and the log-probabilities under the policy of the
    job's start, the frozen base and the trained weights. The gradient of a token that the policy did not sample is
    0. That of a sampled one is the reference's, ``-(p / q) * (advantage + kl * (mean difference - difference))``."""
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.tttd.worker import tttd_advantages, tttd_loss
    from reef.train.tinker_backend.objectives.base import TokenRow
    from reef.train.tinker_backend.objectives.tttd import TttdTinkerAlgorithm

    kl = 0.1
    columns = [list(zip(*tokens, strict=True)) for _, tokens in rows]
    masks = [mask for mask, *_ in columns]
    old, base, new = ([[value / 10 for value in column[i]] for column in columns] for i in (1, 2, 3))
    sampled = [o - b for m, q, r in zip(masks, old, base, strict=True) for a, o, b in zip(m, q, r, strict=True) if a]
    mean = sum(sampled) / len(sampled)
    expected = [
        -math.exp(p - o) * (advantage + kl * (mean - (o - b))) if active else 0.0
        for (advantage, _), m, q, r, t in zip(rows, masks, old, base, new, strict=True)
        for active, o, b, p in zip(m, q, r, t, strict=True)
    ]

    tinker = TttdTinkerAlgorithm().inputs(
        [
            TokenRow(tuple(range(len(mask) + 1)), mask, tuple(logprobs), float(advantage))
            for (advantage, _), mask, logprobs in zip(rows, masks, old, strict=True)
        ],
        base,
        kl_coef=kl,
    )
    on_tinker = [
        -math.exp(p - q) * advantage
        for row, trained in zip(tinker, new, strict=True)
        for p, q, advantage in zip(trained, row["logprobs"], row["advantages"], strict=True)
    ]
    assert on_tinker == pytest.approx(expected, rel=1e-6, abs=1e-6)

    lengths = [len(mask) for mask in masks]
    with pytest.MonkeyPatch.context() as patch:
        core = SimpleNamespace(
            mpu=SimpleNamespace(
                get_context_parallel_world_size=lambda: 1,
                is_pipeline_last_stage=lambda: True,
                get_data_parallel_group=lambda: None,
            )
        )
        patch.setitem(sys.modules, "megatron", SimpleNamespace(core=core))
        patch.setitem(sys.modules, "megatron.core", core)
        patch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
        slime_loss = SimpleNamespace(
            get_log_probs_and_entropy=lambda logits, **_: (torch.empty(0), {"log_probs": list(logits.split(lengths))}),
            get_rollout_top_p_logprob_kwargs=lambda *_: {},
        )
        patch.setitem(sys.modules, "slime.backends.megatron_utils.loss", slime_loss)
        batch = {
            "advantages": [torch.full((len(m),), float(a)) for (a, _), m in zip(rows, masks, strict=True)],
            "log_probs": [torch.tensor(values) for values in old],
            "ref_log_probs": [torch.tensor(values) for values in base],
            "loss_masks": [torch.tensor(mask) for mask in masks],
            "unconcat_tokens": [torch.arange(length + 1) for length in lengths],
            "total_lengths": [length + 1 for length in lengths],
            "response_lengths": lengths,
            "step_global_batch_size": 1,
        }
        tttd_advantages(Namespace(kl_coef=kl), batch)
        logits = torch.tensor([value for values in new for value in values], requires_grad=True)
        loss, _ = tttd_loss(Namespace(), batch, logits, torch.mean)
        loss.backward()
    assert logits.grad.tolist() == pytest.approx(expected, rel=1e-4, abs=1e-4)


@pytest.mark.property
def test_tttd_frozen_base_kl_executes_and_centers_masked_tokens(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.tttd.worker import tttd_advantages

    core = SimpleNamespace()
    core.mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        is_pipeline_last_stage=lambda: True,
        get_data_parallel_group=lambda: None,
    )
    megatron = SimpleNamespace(core=core)
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)

    for mask in product((0, 1), repeat=3):
        data = {
            "advantages": [torch.tensor([1.0, 2.0]), torch.tensor([3.0])],
            "log_probs": [torch.tensor([-0.2, -0.5]), torch.tensor([-0.3])],
            "ref_log_probs": [torch.tensor([-0.4, -0.1]), torch.tensor([-0.2])],
            "loss_masks": [torch.tensor(mask[:2]), torch.tensor(mask[2:])],
        }
        args = Namespace(kl_coef=0.1)
        if not any(mask):
            with pytest.raises(ValueError, match="empty loss mask"):
                tttd_advantages(args, data)
            continue
        tttd_advantages(args, data)
        differences = (0.2, -0.4, -0.1)
        mean = sum(d for d, active in zip(differences, mask, strict=True) if active) / sum(mask)
        expected = [i + 1 + 0.1 * mask[i] * (mean - d) for i, d in enumerate(differences)]
        assert torch.cat(data["advantages"]).tolist() == pytest.approx(expected)
        assert torch.cat(data["returns"]).tolist() == pytest.approx(expected)
        assert torch.cat(data["tttd_base_logp_diff"]).tolist() == pytest.approx([mean] * 3, abs=1e-7)
        data["returns"][0].zero_()
        assert torch.cat(data["advantages"]).tolist() == pytest.approx(expected)


@pytest.mark.property
@settings(deadline=None, max_examples=20)
@given(st.integers(2, 8), st.integers(1, 99), st.integers(1, 40))
@example(2, 1, 1)
def test_segmented_tttd_preserves_advantages_or_rejects_the_first_invalid_row(count, offset, reward):
    def row(name, score):
        return replace(policy_trajectory(name, (5, 1), (1,), (-0.1,), float(score)), group_id="g")

    def prepare(rows):
        return prepare_slime_job(
            JobData("segments", (*rows, row("b", 0), row("c", 0))), TTTD, {}, StepScheduling(), step_size=8
        )

    winner = row("a", reward)
    parts = [winner.with_training(segment={"index": i, "count": count}) for i in range(count)]
    uncut = prepare([winner]).payload
    split = prepare(parts).payload
    assert uncut is not None and split is not None
    first, *others = uncut["advantages"]
    assert split["advantages"] == [first] * count + others
    index = 1 + (offset - 1) % (count - 1)
    altered = parts.copy()
    altered[index] = row("a", 0).with_training(segment={"index": index, "count": count})
    with pytest.raises(ValueError, match="share the same reward"):
        prepare(altered)
    with pytest.raises(ValueError, match=f"expected segment {index} of {count}"):
        prepare(parts[:index] + parts[index + 1 :])
