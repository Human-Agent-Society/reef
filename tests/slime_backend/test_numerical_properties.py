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

pytestmark = pytest.mark.property


# Fixes: af1ce7f80
@settings(deadline=None, max_examples=50)
@given(st.lists(st.integers(-3, 3), min_size=2, max_size=20), st.integers(-(2**23), 2**23))
@example([0, 0, 0], 2**23)
@example([2, 1, 0, 2], -(2**23))
def test_common_logit_shift_preserves_gathers_and_gradients(row, shift):
    """All integers remain exactly representable. Compare shifted FP32 to unshifted FP64, with duplicate ids."""
    logits = torch.tensor([[x + shift for x in row]], dtype=torch.float32, requires_grad=True)
    ids = torch.tensor([[0, len(row) - 1, 0]])
    cache = vocab_parallel_global_lse(logits, None, keep_shift=True)
    gathered = gather_log_probs_at_ids(logits, ids, None, 1, 0, log_sum_exp=cache)
    reference = torch.tensor([row], dtype=torch.float64, requires_grad=True)
    expected = torch.log_softmax(reference, dim=1).gather(1, ids)
    torch.testing.assert_close(gathered, expected.float())
    gathered.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(logits.grad, reference.grad.float())
    assert logits.grad.sum().item() == pytest.approx(0.0, abs=2e-6)


# Fixes: 5c4ec6b9f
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
    result = centering_term(trainer, sampler, torch.ones(1), PolicyGradientWeight("none"), tail / 2)
    assert not result.tail_clipped.item()
    assert result.tail_ratio.item() == pytest.approx(ratio, rel=1e-12)
    result.term.sum().backward()
    torch.testing.assert_close(trainer.grad, sampler.exp() - ratio * trainer.detach().exp())


# Fixes: e98a2ac7d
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
    loss = sum_of_weighted_sample_means([logits.new_empty(0)], None, [1.0], torch.sum, logits)
    loss.backward()
    assert loss.item() == 0.0
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


@example(10**309)
@given(st.integers(1 << 1024, 1 << 4096))
def test_unrepresentable_caps_are_configuration_errors(upper):
    for kind in ("truncated", "masked"):
        with pytest.raises(ValueError, match="finite"):
            PolicyGradientWeight(kind, upper=upper)
