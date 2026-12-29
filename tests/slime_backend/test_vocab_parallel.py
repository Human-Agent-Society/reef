"""A common logit offset cannot change a probability or the gradient of log-sum-exp."""

import math

import pytest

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


@pytest.mark.parametrize("offset", [0, 2**20, 2**28, -(2**28)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gathered_log_probs_and_gradients_are_invariant_to_a_common_shift(offset, dtype):
    # The row maximum is tied. The last token has negligible mass but remains a valid target.
    logits = torch.tensor([[offset, offset, offset, offset - 2**22]], dtype=dtype, requires_grad=True)
    ids = torch.tensor([[0, 2, 2]])
    selected = gather_log_probs_at_ids(logits, ids, None, 1, 0)
    torch.testing.assert_close(selected, torch.full_like(selected, -math.log(3)))
    selected.sum().backward()
    # Counts [1, 0, 2, 0] minus three copies of the softmax.
    torch.testing.assert_close(logits.grad.float(), torch.tensor([[0.0, -1.0, 1.0, 0.0]]))
