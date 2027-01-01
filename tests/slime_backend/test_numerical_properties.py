"""CPU numerical checks on the real Slime loss helpers at tensor parallel world size one."""

import math

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from reef.train.slime_backend.objectives.base import PolicyGradientWeight
from reef.train.slime_backend.objectives.distill.objective import sum_of_weighted_sample_means
from reef.train.slime_backend.objectives.score_centering.term import centering_term
from reef.train.slime_backend.vocab_parallel import gather_log_probs_at_ids, vocab_parallel_global_lse


# Fixes: af1ce7f80
@pytest.mark.property
@settings(deadline=None, max_examples=50)
@given(st.lists(st.integers(-3, 3), min_size=2, max_size=20), st.integers(-(2**23), 2**23))
@example([0, 0, 0], 2**23)
@example([2, 1, 0, 2], -(2**23))
def test_common_logit_shift_preserves_gathers_and_gradients(row, shift):
    """All integers remain exactly representable. Compare shifted FP32 to unshifted FP64, with duplicate ids."""
    logits = torch.tensor([[x + shift for x in row]], dtype=torch.float32, requires_grad=True)
    ids = torch.tensor([[0, len(row) - 1, 0]])
    reference = torch.tensor([row], dtype=torch.float64, requires_grad=True)
    expected = torch.log_softmax(reference, dim=1).gather(1, ids)
    # Uncached and cached gathers must agree for signed upstream gradients.
    for coefficients in (torch.ones(1, 3), torch.tensor([[1.0, -2.0, 0.25]])):
        (dense,) = torch.autograd.grad((expected * coefficients).sum(), reference, retain_graph=True)
        for reuse in (False, True):
            cache = vocab_parallel_global_lse(logits, None, keep_shift=True) if reuse else None
            gathered = gather_log_probs_at_ids(logits, ids, None, 1, 0, log_sum_exp=cache)
            torch.testing.assert_close(gathered, expected.float())
            (grad,) = torch.autograd.grad((gathered * coefficients).sum(), logits)
            torch.testing.assert_close(grad, dense.float())
            assert grad.sum().item() == pytest.approx(0.0, abs=2e-6)


# Fixes: 5c4ec6b9f
@pytest.mark.property
@settings(deadline=None, max_examples=40)
@given(st.integers(56, 100), st.integers(2, 8), st.integers(0, 5))
def test_tiny_unobserved_mass_survives_rounding(power, ratio, runners_up):
    """Construct head logs from known tail masses, below the precision of 1 - exp(log_p)."""
    tail = math.ldexp(1.0, -power)
    other = tail / 4

    def head(mass):
        return torch.tensor(
            [[math.log(other)] * runners_up + [math.log1p(-mass - other * runners_up)]], dtype=torch.float64
        )

    trainer = head(tail).requires_grad_()
    sampler = head(ratio * tail)
    for floor, expected_ratio in ((tail / 2, ratio), (tail * 1.5, ratio / 1.5), (tail * ratio * 2, 1.0)):
        for shift in range(runners_up + 1):
            result = centering_term(
                trainer.roll(shift, 1), sampler.roll(shift, 1), torch.ones(1), PolicyGradientWeight("none"), floor
            )
            assert result.tail_clipped.item() == (floor > tail)
            assert result.tail_ratio.item() == pytest.approx(expected_ratio, rel=1e-12)
            (gradient,) = torch.autograd.grad(result.term.sum(), trainer)
            torch.testing.assert_close(gradient, sampler.exp() - expected_ratio * trainer.detach().exp())


# Fixes: e98a2ac7d
@pytest.mark.property
@settings(deadline=None, max_examples=30)
@given(
    st.sampled_from([torch.float16, torch.bfloat16, torch.float32]),
    st.integers(2, 30),
    st.sampled_from(("zero", "normal", "overflow", "max", "min")),
)
@example(torch.float16, 2, "overflow")
@example(torch.bfloat16, 2, "max")
@example(torch.float32, 2, "min")
def test_prompt_only_shards_have_zero_loss_and_zero_gradient(dtype, width, magnitude):
    """The differentiable zero for an empty response must be independent of the sum of prompt logits."""
    maximum = torch.finfo(dtype).max
    value = {"zero": 0.0, "normal": 4.0, "overflow": maximum / 2, "max": maximum, "min": -maximum}[magnitude]
    logits = torch.full((1, 2, width), value, dtype=dtype, requires_grad=True)
    for count in (1, 3):
        empty = [logits.new_empty(0) for _ in range(count)]
        for importance in (None, empty):
            loss = sum_of_weighted_sample_means(empty, importance, [1.0] * count, torch.sum, logits)
            (grad,) = torch.autograd.grad(loss, logits)
            assert loss.item() == 0.0
            torch.testing.assert_close(grad, torch.zeros_like(logits))
    # A real response elsewhere in a microbatch keeps its full weight next to the empty shards.
    response = logits.new_tensor([2.0, -4.0], requires_grad=True)
    loss = sum_of_weighted_sample_means([empty[0], response, empty[1]], None, [4.0, 0.5, 7.0], torch.sum, logits)
    (grad,) = torch.autograd.grad(loss, response)
    assert loss.item() == -1.0
    torch.testing.assert_close(grad, torch.full_like(response, 0.5))


@pytest.mark.property
@example(10**309)
@given(st.integers(1 << 1024, 1 << 4096))
def test_finite_caps_accept_the_largest_float_and_reject_unrepresentable_bounds(upper):
    for kind in ("truncated", "masked"):
        with pytest.raises(ValueError, match="finite"):
            PolicyGradientWeight(kind, upper=upper)

        with pytest.raises(ValueError, match="finite"):
            PolicyGradientWeight(kind, upper=-upper)
        maximum = float.fromhex("0x1.fffffffffffffp1023")
        assert PolicyGradientWeight(kind, upper=maximum).upper == maximum
    with pytest.raises(ValueError, match="finite"):
        PolicyGradientWeight("masked", lower=upper, upper=maximum)
