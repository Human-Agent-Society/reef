"""A common logit offset cannot change a probability or the gradient of log-sum-exp."""

import math

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from reef.train.slime_backend.vocab_parallel import gather_log_probs_at_ids, vocab_parallel_global_lse


@pytest.mark.parametrize("width", [2, 4, 16, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_uniform_rows_have_unit_gradient_mass_after_a_common_shift(width, dtype):
    offsets = torch.tensor([0, 128, 2**16, 2**20, 2**24, 2**28, -(2**28)], dtype=dtype)
    logits = offsets[:, None].expand(-1, width).clone().requires_grad_()
    lse = vocab_parallel_global_lse(logits, None)
    lse.sum().backward()
    torch.testing.assert_close(logits.grad.float(), torch.full(logits.shape, 1 / width))
    torch.testing.assert_close(logits.grad.float().sum(-1), torch.ones(len(offsets)))


@pytest.mark.property
@settings(deadline=None, max_examples=30)
@given(st.sampled_from([torch.float32, torch.bfloat16]), st.integers(0, 28), st.integers(2, 15), st.integers(1, 5))
@example(torch.bfloat16, 28, 3, 2)
@example(torch.float32, 28, 3, 2)
def test_gathered_log_probs_and_gradients_are_invariant_to_a_common_shift(dtype, power, width, repeats):
    # Large ties and a vanishing tail have an exact counting oracle independent of softmax precision.
    offsets = torch.tensor([0, 2**power, -(2**power)], dtype=dtype)
    logits = offsets[:, None].expand(-1, width + 1).clone()
    logits[:, -1] -= 2**22
    logits.requires_grad_()
    ids = torch.tensor([[0, *([width - 1] * repeats)]]).expand(len(offsets), -1)
    selected = gather_log_probs_at_ids(logits, ids, None, 1, 0)
    torch.testing.assert_close(selected, torch.full_like(selected, -math.log(width)))
    selected.sum().backward()
    expected = torch.bincount(ids[0], minlength=width).float() - (repeats + 1) / width
    torch.testing.assert_close(
        logits.grad[:, :-1].float(),
        expected.to(dtype).float().expand(3, -1),
        atol=0.016 if dtype == torch.bfloat16 else 1e-6,
        rtol=0,
    )
    assert torch.count_nonzero(logits.grad[:, -1]) == 0


@pytest.mark.parametrize("custom_backward", [False, True])
def test_reusing_a_normalizer_preserves_the_shift_for_each_sample(custom_backward):
    from reef.train.slime_backend.vocab_parallel import global_log_sum_exp

    # One micro-batch, two different offsets, one normalizer shared by two gathers.
    logits = torch.tensor([[2**28] * 4, [-(2**28)] * 4], dtype=torch.float32, requires_grad=True)
    if custom_backward:
        cache = vocab_parallel_global_lse(logits, None, keep_shift=True)
    else:
        cache = global_log_sum_exp(logits, None, 1, keep_shift=True)
    outputs = []
    for sample, parts in zip(logits.split(1), cache.split(1), strict=True):
        for token in (0, 2):
            ids = torch.tensor([[token]])
            outputs.append(gather_log_probs_at_ids(sample, ids, None, 1, 0, log_sum_exp=parts))
    selected = torch.cat(outputs)
    torch.testing.assert_close(selected, torch.full_like(selected, -math.log(4)))
    selected.sum().backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[0.5, -0.5, 0.5, -0.5]] * 2))
