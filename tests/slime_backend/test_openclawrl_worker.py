"""OpenClaw-RL's loss on CPU torch, against the method written out over the whole vocabulary.

``expected_loss`` computes the reward term, the choice of the teacher candidate and the distillation term token by
token from the student's log-probabilities. It calls no code of ``reef/train``. ``openclawrl_loss`` must give the
same loss, metrics and gradient for every option of the algorithm. The tests run on one micro-batch of three
samples, with the Megatron and Slime batch functions replaced by plain ones (``tests/support/distill_cpu.py``).
"""

from __future__ import annotations

import importlib
import sys
from argparse import Namespace
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from itertools import product
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import HealthCheck, example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("torch")

import torch

pytest.importorskip("slime.utils.ppo_utils")

from reef.train.slime_backend.objectives.openclawrl.algorithm import (
    HINT_SELECTIONS,
    SUBSET_MODES,
    OpenclawrlAlgorithm,
    OpenclawrlSettings,
)
from tests.support.distill_cpu import FakeActor, install_cpu_batch_adapters

pytestmark = pytest.mark.usefixtures("without_torch_compile")

RESPONSE_LENGTHS = [3, 2, 4]
#: The teacher candidates of each sample: two hints, the anchor alone, and three hints.
CANDIDATE_COUNTS = [2, 1, 3]
VOCAB_SIZE = 13
TOP_K = 4


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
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


def teacher_logits(seed: int) -> list[torch.Tensor]:
    """The teacher's logits for each sample, ``[candidates, R, VOCAB_SIZE]``."""
    generator = torch.Generator().manual_seed(seed + 2000)
    return [
        torch.randn(candidates, length, VOCAB_SIZE, generator=generator) * 2.0
        for candidates, length in zip(CANDIDATE_COUNTS, RESPONSE_LENGTHS, strict=True)
    ]


def mean_of(batch: dict) -> Callable[[torch.Tensor], torch.Tensor]:
    """Slime's reduction of the values of ``batch``: the sum over the samples of each one's masked mean."""
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    return get_sum_of_sample_mean(batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], None, False)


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
    for student_indices, teacher_sample in zip(batch["topk_indices"], teacher_logits(seed), strict=True):
        teacher_rows = torch.log_softmax(teacher_sample, dim=-1)
        native = teacher_rows.topk(TOP_K, dim=-1).indices
        if settings.subset_mode == "student":
            indices = student_indices.unsqueeze(0).expand(len(teacher_rows), -1, -1).contiguous()
        else:
            # The teacher's own ids: only some are ids of the student.
            indices = native
        teacher_indices.append(indices)
        teacher_log_probs.append(teacher_rows.gather(-1, indices))
        native_indices.append(native)
    batch["prm_teacher_topk_log_probs_cand"] = teacher_log_probs
    batch["prm_teacher_topk_indices_cand"] = teacher_indices
    batch["prm_teacher_native_topk_indices_cand"] = native_indices
    if step_spans:
        batch["step_wise_step_token_spans"] = [[[0, 1], [1, 3]], [[0, 2]], [[0, 2], [2, 4]]]
    if rollout_log_probs:
        batch["rollout_log_probs"] = [values + 0.05 for values in batch["log_probs"]]
    return args, batch


def chosen_candidates(settings: OpenclawrlSettings, batch: dict, sample: int) -> tuple[list[int], list[int]]:
    """The teacher candidate of each token of one sample, and the ids that it shares with the student's top-K.

    The first candidate is the shortest hint, and it wins a tie. The two optimal rules compare the shared ids for
    each token, or summed over each step of the reply (the whole reply without steps).
    """
    length = batch["response_lengths"][sample]
    if settings.hint_selection == "shortest":
        return [0] * length, [0] * length
    own_ids = batch["prm_teacher_native_topk_indices_cand"][sample].tolist()
    student_ids = batch["topk_indices"][sample].tolist()
    shared = [[len(set(row) & set(ids)) for row, ids in zip(rows, student_ids, strict=True)] for rows in own_ids]
    if settings.hint_selection == "token_optimal":
        spans = [[token, token + 1] for token in range(length)]
    else:
        spans = batch.get("step_wise_step_token_spans", {sample: [[0, length]]})[sample]
    chosen = [0] * length
    for start, end in spans:
        totals = [sum(counts[start:end]) for counts in shared]
        chosen[start:end] = [totals.index(max(totals))] * (end - start)
    return chosen, [shared[candidate][token] for token, candidate in enumerate(chosen)]


def expected_loss(
    settings: OpenclawrlSettings, args: Namespace, batch: dict, logits: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The loss of one micro-batch, and its metrics by their names in ``openclawrl_loss``.

    A step starts from the weights that it trains, so the ratio of the distillation term is 1: only its gradient
    is that of a policy-gradient loss, and its clip fraction is 0.
    """
    totals: dict[str, torch.Tensor] = {}
    log_rows = torch.log_softmax(logits, dim=-1).split(batch["response_lengths"])
    for sample, rows in enumerate(log_rows):
        mask = batch["loss_masks"][sample]
        sampled = batch["unconcat_tokens"][sample][1:]
        chosen, shared_counts = chosen_candidates(settings, batch, sample)
        teacher_ids = batch["prm_teacher_topk_indices_cand"][sample]
        teacher_log_probs = batch["prm_teacher_topk_log_probs_cand"][sample]
        for token, row in enumerate(rows):
            log_prob = row[sampled[token]]
            old, advantage = batch["log_probs"][sample][token], batch["advantages"][sample][token]
            ratio = (log_prob - old).exp()
            clipped = ratio.clamp(1 - args.eps_clip, 1 + args.eps_clip_high)
            log_ratio = log_prob - batch["ref_log_probs"][sample][token]
            values = {
                "grpo_pg_loss": torch.maximum(-ratio * advantage, -clipped * advantage),
                "grpo_pg_clipfrac": (-clipped * advantage > -ratio * advantage).float(),
                "ppo_kl_sampled": old - log_prob,
                "entropy_loss": -(row.exp() * row).sum(),
                "kl_loss": (-log_ratio).exp() - 1 + log_ratio,
            }
            if "rollout_log_probs" in batch:
                values["train_rollout_logprob_abs_diff"] = (log_prob - batch["rollout_log_probs"][sample][token]).abs()
            position = (chosen[token], token)
            teacher = dict(zip(teacher_ids[position].tolist(), teacher_log_probs[position].tolist(), strict=True))
            student_ids = batch["topk_indices"][sample][token].tolist()
            # The teacher subset keeps the ids that the student ranks below its top-K.
            ids = [index for index in student_ids if index in teacher]
            ids = list(teacher) if settings.subset_mode == "teacher" else ids
            if ids:
                current = row[ids]
                weights = torch.softmax(current.detach(), dim=-1)
                gap = torch.tensor([teacher[index] for index in ids]) - current.detach()
                if settings.adv_diff_clip > 0:
                    gap = gap.clamp(-settings.adv_diff_clip, settings.adv_diff_clip)
                recorded = dict(zip(student_ids, batch["topk_log_probs"][sample][token].tolist(), strict=True))
                # The start of the step scored the student's own top-K only, so the teacher subset has no drift.
                drift = torch.zeros(len(ids))
                if settings.subset_mode != "teacher":
                    drift = torch.tensor([recorded[index] for index in ids]) - current.detach()
                values |= {
                    "opd_loss": -(gap * weights * (current - current.detach()).exp()).sum(),
                    "opd_teacher_student_logp_topk_abs_mean": (gap.abs() * weights).sum(),
                    "opd_capture_vs_actor_logp_abs_mean": (drift.abs() * weights).sum(),
                    "opd_subset_size": torch.tensor(float(len(ids))),
                    "sel_overlap_at_k_star": torch.tensor(float(shared_counts[token])),
                    "sel_k_star_mean": torch.tensor(float(chosen[token])),
                }
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + value * mask[token] / mask.sum()
    loss = settings.w_rl * totals["grpo_pg_loss"] + settings.w_opd * totals["opd_loss"]
    loss = loss - args.entropy_coef * totals["entropy_loss"] + args.kl_loss_coef * totals["kl_loss"]
    return loss, totals


def assert_expected_loss(
    worker: ModuleType, settings: OpenclawrlSettings, args: Namespace, batch: dict, seed: int
) -> dict[str, torch.Tensor]:
    """Compare ``openclawrl_loss`` with ``expected_loss``; return the metrics of the worker's loss."""
    expected_logits = student_logits(seed).requires_grad_(True)
    expected, expected_metrics = expected_loss(settings, args, batch, expected_logits)
    expected.backward()
    assert expected_logits.grad is not None
    logits = student_logits(seed).requires_grad_(True)
    loss, metrics = worker.openclawrl_loss(args, batch, logits, mean_of(batch))
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)
    if loss.requires_grad:
        loss.backward()
        assert logits.grad is not None
        torch.testing.assert_close(logits.grad, expected_logits.grad, rtol=1e-4, atol=1e-6)
        assert not logits.grad[torch.cat(batch["loss_masks"]) == 0].any()
    else:
        assert not expected_logits.grad.any()
    torch.testing.assert_close(metrics["loss"], expected.detach(), rtol=1e-5, atol=1e-5)
    # A term that the options turn off reports 0, or does not report its metrics.
    off = {"grpo_pg_loss", "grpo_pg_clipfrac", "ppo_kl_sampled"} if settings.w_rl == 0 else set()
    off |= {"opd_loss"} if settings.w_opd == 0 else set()
    off |= {"entropy_loss"} if args.entropy_coef == 0 else set()
    # The metrics that every step reports, whatever terms are on.
    always = {"grpo_pg_loss", "grpo_pg_clipfrac", "ppo_kl_sampled", "opd_loss", "entropy_loss"}
    assert always <= metrics.keys()
    samples = len(batch["response_lengths"])
    weights = (metrics["w_rl"].item() / samples, metrics["w_opd"].item() / samples)
    assert weights == pytest.approx((settings.w_rl, settings.w_opd))
    for name in metrics.keys() & expected_metrics.keys():
        value = torch.zeros(()) if name in off else expected_metrics[name].detach()
        torch.testing.assert_close(
            metrics[name], value, rtol=1e-4, atol=1e-5, msg=f"{name} expected {value}, got {metrics[name]}"
        )
    assert metrics["opd_pg_clipfrac"].item() == 0.0
    return metrics


DISTILLATION_METRICS = {
    "opd_teacher_student_logp_topk_abs_mean",
    "opd_capture_vs_actor_logp_abs_mean",
    "opd_subset_size",
    "sel_overlap_at_k_star",
    "sel_k_star_mean",
}


@pytest.mark.property
@pytest.mark.parametrize(
    ("subset_mode", "hint_selection", "step_spans"),
    [
        # Only sequence-level selection over multiple candidates can observe step boundaries.
        *((mode, selection, False) for mode in SUBSET_MODES for selection in HINT_SELECTIONS),
        ("student", "sequence_optimal", True),
        ("overlap", "sequence_optimal", True),
        ("teacher", "sequence_optimal", True),
    ],
)
@pytest.mark.parametrize("adv_diff_clip", [1.0, 0.0])
def test_the_loss_distils_the_chosen_candidate_on_the_shared_ids(
    worker: ModuleType, subset_mode: str, hint_selection: str, adv_diff_clip: float, step_spans: bool
) -> None:
    settings = OpenclawrlSettings(
        w_rl=0.5,
        w_opd=2.0,
        adv_diff_clip=adv_diff_clip,
        hint_selection=hint_selection,
        subset_mode=subset_mode,
        topk=TOP_K,
    )
    args, batch = loss_inputs(settings, seed=7, step_spans=step_spans)

    metrics = assert_expected_loss(worker, settings, args, batch, seed=7)

    assert metrics.keys() >= DISTILLATION_METRICS

    # A change of column order preserves token identities and candidate scores.
    permuted = {key: [row.flip(-1) for row in rows] if "topk" in key else rows for key, rows in batch.items()}
    reordered = assert_expected_loss(worker, settings, args, permuted, seed=7)
    torch.testing.assert_close(reordered, metrics, rtol=1e-5, atol=1e-6)


@pytest.mark.property
def test_openclaw_loss_and_gradients_match_full_vocab_for_every_active_term_combination(worker, monkeypatch):
    from reef.train.slime_backend.objectives.openclawrl import distillation

    # Exercise the same minibatch with every subset of reward, distillation, entropy, and KL.
    for rl, opd, entropy, kl, rollout in product((0.0, 1.0), (0.0, 1.0), (0.0, 0.01), (0.0, 0.2), (False, True)):
        settings = OpenclawrlSettings(w_rl=rl, w_opd=opd, topk=TOP_K)
        args, batch = loss_inputs(settings, seed=11, entropy_coef=entropy, kl_loss_coef=kl, rollout_log_probs=rollout)
        with monkeypatch.context() as patch:
            if not entropy:
                # The normalizer must be shared even with both loss branches active.
                lse = Mock(wraps=worker.vocab_parallel_global_lse)
                patch.setattr(worker, "vocab_parallel_global_lse", lse)
                patch.setattr(distillation, "vocab_parallel_global_lse", lse)
                patch.setattr(
                    worker, "get_log_probs_and_entropy", lambda *a, **kw: pytest.fail("redundant full logits")
                )
                patch.setattr(torch, "equal", lambda *a: pytest.fail("host synchronization"))
            metrics = assert_expected_loss(worker, settings, args, batch, seed=11)
            if not entropy:
                lse.assert_called_once()
        assert metrics.keys() & DISTILLATION_METRICS == (DISTILLATION_METRICS if opd else set())
        assert ("kl_loss" in metrics) == bool(kl)
        assert ("train_rollout_logprob_abs_diff" in metrics) == rollout


@pytest.mark.integration
@pytest.mark.parametrize(
    ("subset_mode", "hint_selection", "missing_key", "message"),
    [
        ("student", "sequence_optimal", "topk_indices", "requires both student top-K"),
        ("overlap", "shortest", "prm_teacher_topk_log_probs_cand", r"prm_teacher_topk_indices_cand\)"),
        ("teacher", "shortest", "prm_teacher_topk_indices_cand", r"prm_teacher_topk_indices_cand\)"),
        ("student", "token_optimal", "prm_teacher_native_topk_indices_cand", "per-candidate selection signal"),
    ],
)
def test_the_loss_refuses_a_batch_without_the_top_k_tensors(
    worker: ModuleType, subset_mode: str, hint_selection: str, missing_key: str, message: str
) -> None:
    settings = OpenclawrlSettings(subset_mode=subset_mode, hint_selection=hint_selection, topk=TOP_K)
    args, batch = loss_inputs(settings, seed=3)
    removed = batch.pop(missing_key)

    with pytest.raises(RuntimeError, match=message):
        worker.openclawrl_loss(args, batch, student_logits(3), torch.sum)
    # Repair only the missing field and retry the same batch through the dense objective reference.
    batch[missing_key] = removed
    assert_expected_loss(worker, settings, args, batch, seed=3)


@pytest.mark.integration
def test_select_candidate_per_token_avoids_item_syncs(monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.train.slime_backend.objectives.openclawrl.selection import gather_candidates, select_candidate_per_token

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
    # Every possible two-step split, including a tie in the first segment, must gather the winning rows.
    for split in range(1, overlap.shape[1]):
        spans = [[0, split], [split, 4]]
        selected = select_candidate_per_token(
            overlap,
            hint_selection="sequence_optimal",
            step_token_spans=spans,
            response_length=4,
            device=overlap.device,
        )
        expected = []
        for start, end in spans:
            winner = max(overlap.tolist(), key=lambda row: sum(row[start:end]))
            expected.extend(winner[start:end])
        assert gather_candidates(overlap, selected).tolist() == expected


def forward_with(logits_of: Callable[[torch.Tensor], torch.Tensor], calls: list[int]) -> Callable:
    """Slime's ``forward_only`` for a model whose logits at packed tokens are ``logits_of``.

    ``calls`` receives the number of sequences of each pass.
    """

    def forward(callback, args, model, iterators, num_microbatches):
        data = iterators[0].data
        calls.append(len(data["tokens"]))
        collected: dict[str, list[torch.Tensor]] = {}
        for sample_indices in iterators[0].indices:
            unconcat = [data["tokens"][i] for i in sample_indices]
            _, output = callback(
                logits_of(torch.cat(unconcat))[None],
                args=args,
                unconcat_tokens=unconcat,
                total_lengths=[len(t) for t in unconcat],
                response_lengths=[data["response_lengths"][i] for i in sample_indices],
            )
            for key, rows in output.items():
                collected.setdefault(key, []).extend(rows)
        # Slime returns the rows in the order of the samples, whatever the micro-batches are.
        order = [index for indices in iterators[0].indices for index in indices]
        return {key: [rows[order.index(i)] for i in range(len(order))] for key, rows in collected.items()}

    return forward


@pytest.fixture
def teacher(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """The module of the teacher pass, imported without Megatron."""
    mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_group=lambda: None,
        get_virtual_pipeline_model_parallel_world_size=lambda: 1,
    )

    class FakeIterator:
        def __init__(self, data, indices):
            self.data = data
            self.indices = indices

    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.data", SimpleNamespace(DataIterator=FakeIterator))
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.model", SimpleNamespace(forward_only=None))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    module_name = "reef.train.slime_backend.objectives.openclawrl.teacher"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    try:
        yield importlib.import_module(module_name)
    finally:
        sys.modules.pop(module_name, None)


@pytest.mark.integration
def test_teacher_candidates_score_once_and_restore_student_weights_after_failure(
    monkeypatch: pytest.MonkeyPatch, teacher: ModuleType
) -> None:
    actor = FakeActor()
    actor.args = Namespace(
        seq_length=32, max_tokens_per_gpu=64, rollout_temperature=1.0, openclawrl_subset_mode="student"
    )
    actor.weights_backuper.backup("openclaw_teacher")
    actor.train_step(4.0)
    calls: list[int] = []

    def logits_of(packed: torch.Tensor) -> torch.Tensor:
        assert actor.active == "openclaw_teacher" and (actor.model["w"] == 1).all()
        return torch.outer(packed.float(), torch.arange(1, VOCAB_SIZE + 1).float()).sin()

    monkeypatch.setattr(teacher, "forward_only", forward_with(logits_of, calls))
    rollout_data: dict[str, list] = {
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

    def unavailable(*args):
        assert actor.active == "openclaw_teacher"
        raise OSError("forward failed")

    with monkeypatch.context() as failure:
        failure.setattr(teacher, "forward_only", unavailable)
        with pytest.raises(OSError, match="forward failed"):
            teacher.compute_openclaw_teacher_cands(actor, dict(rollout_data))
    assert actor.active == "actor" and (actor.model["w"] == 5).all()
    teacher.compute_openclaw_teacher_cands(actor, rollout_data)
    assert actor.active == "actor" and (actor.model["w"] == 5).all()
    assert "teacher_tokens_cand" not in rollout_data
    assert calls == [6]
    assert [t.shape for t in rollout_data["prm_teacher_topk_log_probs_cand"]] == [(2, 1, 2), (1, 1, 2), (3, 2, 2)]
    assert [t.shape for t in rollout_data["prm_teacher_native_topk_indices_cand"]] == [
        (2, 1, 2),
        (1, 1, 2),
        (3, 2, 2),
    ]


@pytest.mark.property
@given(
    subset_mode=st.sampled_from(SUBSET_MODES),
    hint_selection=st.sampled_from(HINT_SELECTIONS),
    seed=st.integers(0, 2**20),
    budget=st.integers(8, 64),
    step_spans=st.booleans(),
)
@example(subset_mode="overlap", hint_selection="token_optimal", seed=0, budget=64, step_spans=False)
@example(subset_mode="teacher", hint_selection="sequence_optimal", seed=0, budget=8, step_spans=True)
@hypothesis_settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_the_teacher_pass_fills_the_batch_that_each_subset_mode_distils(
    worker: ModuleType,
    teacher: ModuleType,
    subset_mode: str,
    hint_selection: str,
    seed: int,
    budget: int,
    step_spans: bool,
) -> None:
    """The loss of the batch that the real teacher pass fills is the loss of the whole-vocabulary teacher."""
    options = OpenclawrlSettings(subset_mode=subset_mode, hint_selection=hint_selection, topk=TOP_K)
    args, expected = loss_inputs(options, seed=seed, step_spans=step_spans)
    vars(args).update(seq_length=32, max_tokens_per_gpu=budget, rollout_temperature=1.0)
    teacher_keys = [key for key in expected if key.startswith("prm_teacher_")]
    produced = {key: rows for key, rows in expected.items() if key not in teacher_keys}
    # Each token of each candidate has its own id, which names the row of logits that the teacher gives there.
    produced["tokens"] = [torch.zeros(length, dtype=torch.long) for length in expected["total_lengths"]]
    rows, candidates = [], []
    for length, logits in zip(RESPONSE_LENGTHS, teacher_logits(seed), strict=True):
        candidates.append([])
        for candidate in logits:
            start = sum(len(row) for row in rows)
            rows.append(torch.cat([candidate, torch.zeros(1, VOCAB_SIZE)]))
            candidates[-1].append(list(range(start, start + length + 1)))
    produced["teacher_tokens_cand"] = candidates
    actor = SimpleNamespace(
        args=args,
        model=None,
        weights_backuper=SimpleNamespace(backup=lambda _tag: None),
        _switch_model=lambda _tag: None,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(teacher, "forward_only", forward_with(torch.cat(rows).__getitem__, []))
        teacher.compute_openclaw_teacher_cands(actor, produced)

    for key in teacher_keys:
        for got, wanted in zip(produced[key], expected[key], strict=True):
            torch.testing.assert_close(got, wanted)
    loss, metrics = worker.openclawrl_loss(args, produced, student_logits(seed), mean_of(produced))
    wanted_loss, wanted_metrics = expected_loss(options, args, expected, student_logits(seed))
    assert loss.item() == pytest.approx(wanted_loss.item(), rel=1e-4, abs=1e-5)
    for name in DISTILLATION_METRICS:
        assert metrics[name].item() == pytest.approx(wanted_metrics[name].item(), rel=1e-4, abs=1e-5), name


@pytest.mark.property
@given(
    last_stage=st.booleans(),
    subset_mode=st.sampled_from(SUBSET_MODES),
    budget=st.integers(8, 64),
    samples=st.lists(st.tuples(st.integers(1, 5), st.integers(1, 3)), min_size=1, max_size=5),
)
@example(last_stage=False, subset_mode="student", budget=64, samples=[(1, 1)])
@hypothesis_settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_each_pipeline_stage_runs_the_same_passes_and_can_read_its_micro_batches(
    worker: ModuleType,
    teacher: ModuleType,
    last_stage: bool,
    subset_mode: str,
    budget: int,
    samples: list[tuple[int, int]],
) -> None:
    """Slime gives the rows of a forward pass to the last stage only, but each stage must take part in each pass."""
    actor = FakeActor()
    actor.args = Namespace(
        seq_length=32, max_tokens_per_gpu=budget, rollout_temperature=1.0, openclawrl_subset_mode=subset_mode,
        openclawrl_topk=TOP_K, log_probs_chunk_size=-1,
    )  # fmt: skip
    actor.weights_backuper.backup("openclaw_teacher")
    actor.train_step(4.0)
    batch: dict[str, list] = {
        "tokens": [torch.arange(1, length + 2) for length, _ in samples],
        "response_lengths": [length for length, _ in samples],
        "loss_masks": [torch.ones(length) for length, _ in samples],
        "teacher_tokens_cand": [
            [[9] * (k + 1) + list(range(1, length + 2)) for k in range(count)] for length, count in samples
        ],
    }
    passes: list[int] = []

    def logits_of(packed: torch.Tensor) -> torch.Tensor:
        return torch.outer(packed.float(), torch.arange(1, VOCAB_SIZE + 1).float()).sin()

    score = forward_with(logits_of, passes)

    def stage_forward(callback, args, model, iterators, num_microbatches):
        if last_stage:
            return score(callback, args, model, iterators, num_microbatches)
        passes.append(len(iterators[0].data["tokens"]))
        return {}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(teacher, "forward_only", stage_forward)
        patch.setattr(sys.modules["slime.backends.megatron_utils.model"], "forward_only", stage_forward)
        patch.setitem(sys.modules, "slime.observability.timer", SimpleNamespace(timer=lambda _name: nullcontext()))
        worker.openclawrl_actor_pre_train(actor, batch)

    assert passes == [len(samples), sum(count for _, count in samples)]
    assert actor.active == "actor" and (actor.model["w"] == 5).all()
    # Slime's iterator indexes each key that the batch has, on every stage.
    assert all(len(rows) == len(samples) for rows in batch.values())
    assert ("topk_indices" in batch) == ("prm_teacher_topk_log_probs_cand" in batch) == last_stage


@pytest.mark.property
@given(
    micro_batches=st.sampled_from([((0, 1, 2),), ((0,), (1, 2)), ((2, 0), (1,)), ((1,), (2,), (0,))]),
    subset_mode=st.sampled_from(SUBSET_MODES),
    hint_selection=st.sampled_from(HINT_SELECTIONS),
    weights=st.tuples(st.floats(0, 4), st.floats(0.1, 4)),
    seed=st.integers(0, 2**20),
)
@example(
    micro_batches=((0,), (1, 2)), subset_mode="teacher", hint_selection="token_optimal", weights=(1.0, 2.0), seed=0
)
@hypothesis_settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_the_reported_metrics_do_not_depend_on_the_micro_batches(
    worker: ModuleType,
    micro_batches: tuple[tuple[int, ...], ...],
    subset_mode: str,
    hint_selection: str,
    weights: tuple[float, float],
    seed: int,
) -> None:
    """Slime divides the sum of each metric over the micro-batches by the samples of the step."""
    options = OpenclawrlSettings(
        w_rl=weights[0], w_opd=weights[1], hint_selection=hint_selection, subset_mode=subset_mode, topk=TOP_K
    )
    args, batch = loss_inputs(options, seed=seed, entropy_coef=0.1, kl_loss_coef=0.1, rollout_log_probs=True)
    rows = student_logits(seed).split(RESPONSE_LENGTHS)

    def step_metrics(packing: tuple[tuple[int, ...], ...]) -> dict[str, float]:
        totals: dict[str, float] = {}
        for samples in packing:
            part = {key: [values[sample] for sample in samples] for key, values in batch.items()}
            _, metrics = worker.openclawrl_loss(
                args, part, torch.cat([rows[sample] for sample in samples]), mean_of(part)
            )
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value.item() / len(RESPONSE_LENGTHS)
        return totals

    packed = step_metrics(micro_batches)
    assert packed == pytest.approx(step_metrics(((0, 1, 2),)), rel=1e-4, abs=1e-5)
    assert (packed["w_rl"], packed["w_opd"]) == pytest.approx(weights)
    assert packed["hint_selection_mode_id"] == pytest.approx(
        ("shortest", "token_optimal", "sequence_optimal").index(hint_selection)
    )
    assert packed["distill_subset_mode_id"] == pytest.approx(("student", "overlap", "teacher").index(subset_mode))


@pytest.mark.property
def test_tied_rare_tokens_share_the_selected_mass_even_when_their_log_probs_are_large(worker: ModuleType) -> None:
    from reef.train.slime_backend.objectives.openclawrl.distillation import local_softmax

    # A likely token lies outside the selected subset. Two selected rare tokens have equal log probability.
    for count in range(1, 6):
        scores = torch.tensor([[0.0, *[-float(2**28)] * count]] * 2)
        mask = torch.tensor([[False, *[True] * count], [False] * (count + 1)])
        expected = torch.tensor([[0.0, *[1 / count] * count], [0.0] * (count + 1)])
        torch.testing.assert_close(local_softmax(scores, mask), expected)
