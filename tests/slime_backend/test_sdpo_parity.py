"""SDPO top-K plus tail: independent dense value and gradient checks."""

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from reef.train.slime_backend.objectives.distill.objective import restricted_divergence
from reef.train.slime_backend.objectives.distill.reduction import token_importance_weights
from reef.train.slime_backend.vocab_parallel import gather_log_probs_at_ids, native_topk_ids


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.integers(0, 3000), st.integers(5, 23), st.integers(1, 23))
@example(219, 11, 4)
def test_student_support_values_and_gradients_match_dense_tail_buckets_at_any_width(seed, vocab, width):
    for k in sorted({1, min(width, vocab), vocab // 2, vocab}):
        for divergence in ("forward", "reverse", "jsd"):
            check_tail(seed, vocab, k, divergence)


def check_tail(seed, vocab, k, divergence):
    rng = torch.Generator().manual_seed(seed)
    logits = torch.randn(5, vocab, generator=rng, dtype=torch.float64).requires_grad_()
    teacher = torch.randn(5, vocab, generator=rng, dtype=torch.float64).log_softmax(-1)
    ids = native_topk_ids(logits.detach(), k, None, 1, 0)
    assert torch.equal(ids.sort(1).values, logits.detach().argsort(descending=True)[:, :k].sort(1).values)
    student_at = gather_log_probs_at_ids(logits, ids, None, 1, 0)
    teacher_at = teacher.gather(-1, ids)
    got = restricted_divergence(student_at, teacher_at, divergence=divergence, distribution="tail")
    grad = torch.autograd.grad(got.sum(), logits)[0]

    dense = logits.detach().clone().requires_grad_()
    p = dense.softmax(-1).gather(-1, ids)
    q = teacher.exp().gather(-1, ids)
    # The author's 1e-7 log-mass cap is only material at full support.
    floor = -torch.expm1(torch.tensor(-1e-7, dtype=torch.float64))
    p = torch.cat((p, (1 - p.sum(-1, keepdim=True)).clamp_min(floor)), -1)
    q = torch.cat((q, (1 - q.sum(-1, keepdim=True)).clamp_min(floor)), -1)
    if divergence == "forward":
        expected = (q * (q.log() - p.log())).sum(-1)
    elif divergence == "reverse":
        expected = (p * (p.log() - q.log())).sum(-1)
    else:
        mixture = (p + q) / 2
        expected = ((p * (p.log() - mixture.log()) + q * (q.log() - mixture.log())) / 2).sum(-1)
    expected_grad = torch.autograd.grad(expected.sum(), dense)[0]
    torch.testing.assert_close(got, expected, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-8, atol=1e-8)


@pytest.mark.property
def test_tail_mass_is_not_renormalized_away():
    student = torch.tensor([[0.7, 0.2]]).log()
    # The normalized head ignores a common scale. Accounting for the missing mass distinguishes every scale.
    scales = torch.tensor([1.0, 0.75, 0.5, 0.25])
    teacher = student + scales[:, None].log()
    student = student.expand_as(teacher)
    normalized = restricted_divergence(student, teacher, divergence="jsd")
    tails = restricted_divergence(student, teacher, divergence="jsd", distribution="tail")
    torch.testing.assert_close(normalized, torch.zeros_like(normalized), rtol=0, atol=1e-7)
    assert tails[0].item() == pytest.approx(0, abs=1e-7)
    assert tails[2] > 0.1
    assert torch.all(tails.diff() > 0)


@pytest.mark.property
def test_token_importance_weights_are_detached_and_clipped_independently():
    student = torch.tensor([0.0, -2.0, -100.0], requires_grad=True)
    rollout = torch.tensor([-2.0, -1.0, 0.0])
    raw = torch.tensor([torch.e**2, 1.0 / torch.e, torch.exp(torch.tensor(-20.0))])
    for cap in (0.25, 2.0, 10.0):
        weights = token_importance_weights(student, rollout, cap)
        torch.testing.assert_close(weights, raw.clamp_max(cap), atol=0.0, rtol=1e-6)
        assert not weights.requires_grad
        torch.testing.assert_close(token_importance_weights(student - 2, rollout - 2, cap), weights)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.integers(1, 6), min_size=2, max_size=8))
@example([1, 2])
@example([3, 2, 2, 4, 1])
def test_duplicate_teacher_prompts_follow_each_student_across_packing_budgets(tokens):
    for budget in (3, 6, 3 * len(tokens)):
        with pytest.MonkeyPatch.context() as patch:
            check_packing(patch, tokens, budget)


def check_packing(monkeypatch, tokens, budget):
    """The teacher scores each student's chosen ids, through packing and for identical teacher prompts."""
    import sys
    from types import SimpleNamespace

    from reef.train.slime_backend.objectives.distill import teacher
    from reef.train.slime_backend.objectives.sdpo.algorithm import SdpoAlgorithm, SdpoSettings

    mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_group=lambda: None,
        get_virtual_pipeline_model_parallel_world_size=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(teacher, "TEACHER_CACHE", [])
    settings = SdpoSettings(top_k=1, teacher_update_rate=1)
    args = SimpleNamespace(seq_length=32, max_tokens_per_gpu=budget, rollout_temperature=1.0, log_probs_chunk_size=2)
    SdpoAlgorithm().apply_driver_options(args, settings)

    class Iterator:
        def __init__(self, data, indices):
            self.data = data
            self.indices = indices

    passes = []

    def forward_only(callback, args, model, iterators, num_microbatches):
        """Slime's pass: the callback sees the microbatches in schedule order, their samples packed end to end."""
        data = iterators[0].data
        student_pass = not passes
        passes.append([])
        collected = {}
        for sample_indices in iterators[0].indices:
            unconcat_tokens = [data["tokens"][index] for index in sample_indices]
            total_lengths = [len(tokens) for tokens in unconcat_tokens]
            logits = torch.zeros(1, sum(total_lengths), 7)
            offset = 0
            for tokens, length in zip(unconcat_tokens, total_lengths, strict=True):
                # The row predicting a sequence's one response token is its second to last.
                if student_pass:
                    logits[0, offset + length - 2, int(tokens[0])] = 3.0
                else:
                    logits[0, offset + length - 2] = torch.arange(7).float()
                offset += length
            passes[-1].append(list(sample_indices))
            _, output = callback(
                logits,
                args=args,
                unconcat_tokens=unconcat_tokens,
                total_lengths=total_lengths,
                response_lengths=[1] * len(unconcat_tokens),
            )
            for key, rows in output.items():
                collected.setdefault(key, []).extend(rows)
        return collected

    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.data", SimpleNamespace(DataIterator=Iterator))
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.model", SimpleNamespace(forward_only=forward_only))
    identical_teacher = torch.tensor([0, 2, 3])
    batch = {
        "tokens": [torch.tensor([token, 2, 3]) for token in tokens],
        "teacher_tokens": [identical_teacher] * len(tokens),
        "response_lengths": [1] * len(tokens),
        "loss_masks": [torch.ones(1) for _ in tokens],
    }
    actor = SimpleNamespace(args=args, model=object())
    teacher.compute_teacher_rows(actor, batch, teacher.process_teacher_weights(settings), settings)
    assert len(passes) == 2
    for schedule in passes:
        assert sorted(i for indices in schedule for i in indices) == list(range(len(tokens)))
        assert len(schedule) == (len(tokens) * 3 + budget - 1) // budget
        assert all(len(indices) * 3 <= budget for indices in schedule)
    assert [row.item() for row in batch["distill_teacher_topk_ids"]] == tokens
    expected = torch.arange(7).float().log_softmax(-1)
    torch.testing.assert_close(torch.cat(batch["distill_teacher_topk_log_probs"]).flatten(), expected[tokens])
    torch.testing.assert_close(torch.cat(batch["distill_teacher_sampled_log_probs"]), expected[3].expand(len(tokens)))


@pytest.mark.integration
def test_selected_ids_follow_the_packing_schedule(monkeypatch):
    import sys
    from types import SimpleNamespace

    from reef.train.slime_backend.objectives.distill.teacher import TeacherTopKAtSelectedIds, pack_forward_schedule

    mpu = SimpleNamespace(get_context_parallel_world_size=lambda: 1, get_tensor_model_parallel_group=lambda: None)
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    schedule = pack_forward_schedule([3, 3, 3], budget=6)
    ids = [torch.tensor([[token]]) for token in (1, 3, 5)]
    callback = TeacherTopKAtSelectedIds(schedule, ids)
    with pytest.raises(ValueError, match="packing schedule"):
        callback(
            torch.zeros(1, 3, 7),
            args=None,
            unconcat_tokens=[torch.tensor([1, 2, 3])],
            total_lengths=[3],
            response_lengths=[1],
        )
    callback = TeacherTopKAtSelectedIds(schedule, ids)
    logits = torch.arange(7).float()
    for indices in schedule:
        _, output = callback(
            logits.expand(1, 3 * len(indices), -1),
            args=SimpleNamespace(distill_top_k=1, rollout_temperature=1.0, log_probs_chunk_size=1),
            unconcat_tokens=[torch.tensor([1, 2, 3])] * len(indices),
            total_lengths=[3] * len(indices),
            response_lengths=[1] * len(indices),
        )
        selected = torch.cat(output["distill_teacher_topk_ids"]).flatten()
        assert selected.tolist() == [[1, 3, 5][i] for i in indices]
        torch.testing.assert_close(
            torch.cat(output["distill_teacher_topk_log_probs"]).flatten(), logits.log_softmax(-1)[selected]
        )
    with pytest.raises(RuntimeError, match="more microbatches"):
        callback(logits, args=None, unconcat_tokens=[], total_lengths=[], response_lengths=[])
