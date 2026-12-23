"""OpenClaw-RL's loss on CPU torch: the steps that the built-in ``openclawrl`` algorithm writes out against the loss as
one function.

``reef/train/slime_backend/objectives/openclawrl/worker.py`` writes the loss as steps, and ``distillation.py`` holds
the distillation term. For every option of the algorithm they must give what the one-function loss gave
(``tests/slime_backend/openclawrl_topk_loss_reference.py``): the same loss, metrics and gradient, bit for bit. The
tests run both on one micro-batch of three samples, with the Megatron and Slime batch functions replaced by plain
ones (``tests/support/distill_cpu.py``).
"""

from __future__ import annotations

import importlib
import sys
from argparse import Namespace
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("slime.utils.ppo_utils")

from tests.slime_backend.openclawrl_topk_loss_reference import reference_loss
from tests.support.distill_cpu import install_cpu_batch_adapters

from reef.train.slime_backend.objectives.openclawrl.algorithm import (
    HINT_SELECTIONS,
    SUBSET_MODES,
    OpenclawrlAlgorithm,
    OpenclawrlSettings,
)

pytestmark = pytest.mark.usefixtures("without_torch_compile")

RESPONSE_LENGTHS = [3, 2, 4]
#: The teacher candidates of each sample: two hints, the anchor alone, and three hints.
CANDIDATE_COUNTS = [2, 1, 3]
VOCAB_SIZE = 13
TOP_K = 4


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The worker module, imported with CPU functions in place of Megatron's and Slime's batch functions."""
    install_cpu_batch_adapters(monkeypatch)
    loss_module = sys.modules["slime.backends.megatron_utils.loss"]
    log_probs_only = loss_module.get_log_probs_and_entropy

    def log_probs_and_entropy(logits, *, with_entropy, **options):
        """The adapter's log-probabilities, with the entropy of each response row when the loss asks for it."""
        _, output = log_probs_only(logits, with_entropy=with_entropy, **options)
        if with_entropy:
            entropy = -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1)
            output["entropy"] = list(entropy.split(options["response_lengths"]))
        return None, output

    monkeypatch.setattr(loss_module, "get_log_probs_and_entropy", log_probs_and_entropy)
    module_name = "reef.train.slime_backend.objectives.openclawrl.worker"
    previous = sys.modules.pop(module_name, None)
    try:
        yield importlib.import_module(module_name)
    finally:
        sys.modules.pop(module_name, None)
        if previous is not None:
            sys.modules[module_name] = previous


def student_logits(seed: int) -> torch.Tensor:
    """The response rows of the three samples, end to end: ``[sum of R, VOCAB_SIZE]`` in float32."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(sum(RESPONSE_LENGTHS), VOCAB_SIZE, generator=generator) * 2.0


def loss_inputs(
    settings: OpenclawrlSettings,
    *,
    seed: int,
    entropy_coef: float = 0.0,
    kl_loss_coef: float = 0.0,
    step_spans: bool = False,
    rollout_log_probs: bool = False,
) -> tuple[Namespace, dict]:
    """The worker's arguments and one micro-batch of three samples, as the pre-train hook leaves it."""
    generator = torch.Generator().manual_seed(seed + 1000)
    logits = student_logits(seed)
    sampled = torch.randint(0, VOCAB_SIZE, (sum(RESPONSE_LENGTHS),), generator=generator)
    # The weights of the step's start differ a little from the trained ones.
    old_rows = torch.log_softmax(logits + 0.3 * torch.sin(logits), dim=-1)
    old_topk = old_rows.topk(TOP_K, dim=-1)
    args = Namespace(
        eps_clip=0.2,
        eps_clip_high=0.3,
        entropy_coef=entropy_coef,
        use_kl_loss=kl_loss_coef != 0.0,
        kl_loss_coef=kl_loss_coef,
        kl_loss_type="low_var_kl",
        calculate_per_token_loss=False,
    )
    OpenclawrlAlgorithm().apply_driver_options(args, settings)
    batch: dict = {
        "total_lengths": [length + 1 for length in RESPONSE_LENGTHS],
        "response_lengths": RESPONSE_LENGTHS,
        "unconcat_tokens": [torch.cat([torch.tensor([0]), tokens]) for tokens in sampled.split(RESPONSE_LENGTHS)],
        "loss_masks": [torch.tensor([1.0, 0.0, 1.0]), torch.ones(2), torch.ones(4)],
        "log_probs": list(old_rows.gather(-1, sampled[:, None])[:, 0].split(RESPONSE_LENGTHS)),
        "advantages": [
            torch.full((length,), score) for length, score in zip(RESPONSE_LENGTHS, (1.0, -1.0, 0.0), strict=True)
        ],
        "topk_indices": list(old_topk.indices.split(RESPONSE_LENGTHS)),
        "topk_log_probs": list(old_topk.values.split(RESPONSE_LENGTHS)),
        "ref_log_probs": list((old_rows.gather(-1, sampled[:, None])[:, 0] - 0.1).split(RESPONSE_LENGTHS)),
    }
    teacher_log_probs, teacher_indices, native_indices = [], [], []
    for student_indices, candidate_count in zip(batch["topk_indices"], CANDIDATE_COUNTS, strict=True):
        response_length = student_indices.size(0)
        teacher_rows = torch.log_softmax(
            torch.randn(candidate_count, response_length, VOCAB_SIZE, generator=generator) * 2.0, dim=-1
        )
        native = teacher_rows.topk(TOP_K, dim=-1).indices
        if settings.subset_mode == "overlap":
            # The teacher's own ids: only some are ids of the student.
            indices = native
        else:
            indices = student_indices.unsqueeze(0).expand(candidate_count, -1, -1).contiguous()
        teacher_indices.append(indices)
        teacher_log_probs.append(teacher_rows.gather(-1, indices))
        native_indices.append(native)
    if settings.subset_mode == "teacher":
        batch["prm_teacher_topk_log_probs"] = [rows[0] for rows in teacher_log_probs]
        batch["prm_teacher_topk_indices"] = [indices[0] for indices in teacher_indices]
    else:
        batch["prm_teacher_topk_log_probs_cand"] = teacher_log_probs
        batch["prm_teacher_topk_indices_cand"] = teacher_indices
        batch["prm_teacher_native_topk_indices_cand"] = native_indices
    if step_spans:
        batch["step_wise_step_token_spans"] = [[[0, 1], [1, 3]], [[0, 2]], [[0, 2], [2, 4]]]
    if rollout_log_probs:
        batch["rollout_log_probs"] = [values + 0.05 for values in batch["log_probs"]]
    return args, batch


def loss_and_gradient(loss_function, args: Namespace, batch: dict, seed: int) -> tuple:
    """The loss, the metrics and the gradient on the student's logits of one loss function."""
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    logits = student_logits(seed).requires_grad_(True)
    reduce = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], None, args.calculate_per_token_loss
    )
    loss, metrics = loss_function(args, batch, logits, reduce)
    gradient = None
    if loss.requires_grad:
        loss.backward()
        gradient = logits.grad
    return loss.detach(), metrics, gradient


def assert_same_result(result: tuple, expected: tuple) -> None:
    loss, metrics, gradient = result
    expected_loss, expected_metrics, expected_gradient = expected
    torch.testing.assert_close(loss, expected_loss, rtol=1e-5, atol=1e-6)
    assert list(metrics) == list(expected_metrics)
    for name, value in metrics.items():
        if value.dtype.is_floating_point:
            torch.testing.assert_close(value, expected_metrics[name], rtol=1e-5, atol=1e-6)
        else:
            assert torch.equal(value, expected_metrics[name]), name
    assert (gradient is None) == (expected_gradient is None)
    if gradient is not None:
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("subset_mode", SUBSET_MODES)
@pytest.mark.parametrize("hint_selection", HINT_SELECTIONS)
@pytest.mark.parametrize(("w_rl", "w_opd"), [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.5, 2.0)])
@pytest.mark.parametrize("adv_diff_clip", [1.0, 0.0])
@pytest.mark.parametrize("step_spans", [False, True])
def test_the_written_out_loss_is_the_one_function_loss(
    worker: ModuleType,
    subset_mode: str,
    hint_selection: str,
    w_rl: float,
    w_opd: float,
    adv_diff_clip: float,
    step_spans: bool,
) -> None:
    settings = OpenclawrlSettings(
        w_rl=w_rl,
        w_opd=w_opd,
        adv_diff_clip=adv_diff_clip,
        hint_selection=hint_selection,
        subset_mode=subset_mode,
        topk=TOP_K,
    )
    args, batch = loss_inputs(settings, seed=7, step_spans=step_spans)
    expected = loss_and_gradient(reference_loss, args, batch, seed=7)

    result = loss_and_gradient(worker.openclawrl_loss, args, batch, seed=7)

    assert_same_result(result, expected)
    loss, metrics, gradient = result
    assert torch.isfinite(loss)
    assert ("sel_k_star_mean" in metrics) == (w_opd != 0.0)
    assert gradient is not None and gradient.abs().sum() > 0


@pytest.mark.unit
@pytest.mark.parametrize(("w_rl", "w_opd"), [(1.0, 1.0), (0.0, 0.0)])
@pytest.mark.parametrize("entropy_coef", [0.0, 0.01])
@pytest.mark.parametrize("kl_loss_coef", [0.0, 0.2])
@pytest.mark.parametrize("rollout_log_probs", [False, True])
def test_the_written_out_loss_keeps_the_entropy_and_kl_terms(
    worker: ModuleType, w_rl: float, w_opd: float, entropy_coef: float, kl_loss_coef: float, rollout_log_probs: bool
) -> None:
    settings = OpenclawrlSettings(w_rl=w_rl, w_opd=w_opd, topk=TOP_K)
    args, batch = loss_inputs(
        settings, seed=11, entropy_coef=entropy_coef, kl_loss_coef=kl_loss_coef, rollout_log_probs=rollout_log_probs
    )
    expected = loss_and_gradient(reference_loss, args, batch, seed=11)

    result = loss_and_gradient(worker.openclawrl_loss, args, batch, seed=11)

    assert_same_result(result, expected)
    metrics = result[1]
    assert ("kl_loss" in metrics) == (kl_loss_coef != 0.0)
    assert ("train_rollout_logprob_abs_diff" in metrics) == rollout_log_probs


@pytest.mark.unit
@pytest.mark.parametrize(
    ("subset_mode", "hint_selection", "missing_key", "message"),
    [
        ("student", "sequence_optimal", "topk_indices", "requires both student top-K"),
        ("overlap", "shortest", "prm_teacher_topk_log_probs_cand", r"prm_teacher_topk_indices_cand\)"),
        ("teacher", "shortest", "prm_teacher_topk_indices", r"prm_teacher_topk_indices\)"),
        ("student", "token_optimal", "prm_teacher_native_topk_indices_cand", "per-candidate selection signal"),
    ],
)
def test_the_written_out_loss_refuses_a_batch_without_the_top_k_tensors(
    worker: ModuleType, subset_mode: str, hint_selection: str, missing_key: str, message: str
) -> None:
    settings = OpenclawrlSettings(subset_mode=subset_mode, hint_selection=hint_selection, topk=TOP_K)
    args, batch = loss_inputs(settings, seed=3)
    batch.pop(missing_key)

    for loss_function in (reference_loss, worker.openclawrl_loss):
        with pytest.raises(RuntimeError, match=message):
            loss_and_gradient(loss_function, args, batch, seed=3)


@pytest.mark.unit
def test_openclawrl_loss_shares_one_global_lse_without_entropy(
    worker: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.train.slime_backend.objectives.openclawrl import distillation as distill_module

    settings = OpenclawrlSettings(w_rl=1.0, w_opd=1.0, subset_mode="student", hint_selection="shortest", topk=TOP_K)
    args, batch = loss_inputs(settings, seed=7)
    loss_module = sys.modules["slime.backends.megatron_utils.loss"]
    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *_a, **_kw: pytest.fail("must skip get_log_probs_and_entropy when entropy_coef == 0"),
    )
    lse_calls = 0
    original_lse = worker.vocab_parallel_global_lse

    def counting_lse(*a, **kw):
        nonlocal lse_calls
        lse_calls += 1
        return original_lse(*a, **kw)

    monkeypatch.setattr(worker, "vocab_parallel_global_lse", counting_lse)
    monkeypatch.setattr(distill_module, "vocab_parallel_global_lse", counting_lse)
    equal_calls = 0
    original_equal = torch.equal

    def counting_equal(left, right):
        nonlocal equal_calls
        equal_calls += 1
        return original_equal(left, right)

    monkeypatch.setattr(torch, "equal", counting_equal)
    loss_and_gradient(worker.openclawrl_loss, args, batch, seed=7)
    assert lse_calls == 1
    assert equal_calls == 0


@pytest.mark.unit
def test_select_candidate_per_token_avoids_item_syncs(monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.train.slime_backend.objectives.openclawrl.selection import select_candidate_per_token

    overlap = torch.tensor([[1, 2, 0, 1], [3, 0, 4, 2]], dtype=torch.long)
    monkeypatch.setattr(torch.Tensor, "item", lambda _self: pytest.fail("unexpected .item() sync"))
    whole = select_candidate_per_token(
        overlap, hint_selection="sequence_optimal", step_token_spans=None, response_length=4, device=overlap.device
    )
    spanned = select_candidate_per_token(
        overlap,
        hint_selection="sequence_optimal",
        step_token_spans=[[0, 2], [2, 4]],
        response_length=4,
        device=overlap.device,
    )
    assert whole.tolist() == [1, 1, 1, 1]
    assert spanned.tolist() == [0, 0, 1, 1]


@pytest.mark.unit
def test_openclawrl_teacher_flattens_unique_candidates_into_one_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from tests.support.distill_cpu import FakeActor

    mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_group=lambda: None,
        get_virtual_pipeline_model_parallel_world_size=lambda: 1,
    )
    calls: list[int] = []

    class FakeIterator:
        def __init__(self, data, indices):
            self.data = data
            self.indices = indices

    def fake_forward(callback, args, model, iterators, num_microbatches):
        data = iterators[0].data
        calls.append(len(data["tokens"]))
        collected: dict[str, list[torch.Tensor]] = {}
        for sample_indices in iterators[0].indices:
            unconcat = [data["tokens"][i] for i in sample_indices]
            packed = torch.cat(unconcat).float()
            logits = torch.outer(packed, torch.arange(1, VOCAB_SIZE + 1).float()).sin()
            _, output = callback(
                logits[None],
                args=args,
                unconcat_tokens=unconcat,
                total_lengths=[len(t) for t in unconcat],
                response_lengths=[data["response_lengths"][i] for i in sample_indices],
            )
            for key, rows in output.items():
                collected.setdefault(key, []).extend(rows)
        return collected

    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.data", SimpleNamespace(DataIterator=FakeIterator))
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.model", SimpleNamespace(forward_only=fake_forward))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")

    module_name = "reef.train.slime_backend.objectives.openclawrl.teacher"
    sys.modules.pop(module_name, None)
    teacher_mod = importlib.import_module(module_name)
    try:
        actor = FakeActor()
        actor.args = Namespace(seq_length=32, max_tokens_per_gpu=64, rollout_temperature=1.0)
        actor.weights_backuper.backup("openclaw_teacher")
        rollout_data = {
            "tokens": [torch.tensor([1, 2, 3]), torch.tensor([1, 2]), torch.tensor([1, 2, 3, 4])],
            "response_lengths": [1, 1, 2],
            "loss_masks": [torch.ones(1), torch.ones(1), torch.ones(2)],
            "topk_indices": [
                torch.tensor([[0, 1]]),
                torch.tensor([[1, 2]]),
                torch.tensor([[0, 2], [2, 3]]),
            ],
            "teacher_tokens_cand": [
                [[5, 1, 2, 3], [6, 7, 1, 2, 3]],
                [[8, 1, 2]],
                [[9, 1, 2, 3, 4], [10, 1, 2, 3, 4], [11, 1, 2, 3, 4]],
            ],
        }
        teacher_mod.compute_openclaw_teacher_cands(actor, rollout_data)
        assert calls == [6]
        assert [t.shape for t in rollout_data["prm_teacher_topk_log_probs_cand"]] == [(2, 1, 2), (1, 1, 2), (3, 2, 2)]
        assert [t.shape for t in rollout_data["prm_teacher_native_topk_indices_cand"]] == [
            (2, 1, 2),
            (1, 1, 2),
            (3, 2, 2),
        ]
    finally:
        sys.modules.pop(module_name, None)
