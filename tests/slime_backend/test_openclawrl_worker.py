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
from collections.abc import Iterator
from itertools import product
from types import ModuleType
from unittest.mock import Mock

import pytest

pytest.importorskip("torch")

import torch

pytest.importorskip("slime.utils.ppo_utils")

from reef.train.slime_backend.objectives.openclawrl.algorithm import (
    HINT_SELECTIONS,
    SUBSET_MODES,
    OpenclawrlAlgorithm,
    OpenclawrlSettings,
)
from tests.support.distill_cpu import install_cpu_batch_adapters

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


def chosen_candidates(settings: OpenclawrlSettings, batch: dict, sample: int) -> tuple[list[int], list[int]]:
    """The teacher candidate of each token of one sample, and the ids that it shares with the student's top-K.

    The first candidate is the shortest hint, and it wins a tie. The two optimal rules compare the shared ids for
    each token, or summed over each step of the reply (the whole reply without steps).
    """
    length = batch["response_lengths"][sample]
    if settings.subset_mode == "teacher" or settings.hint_selection == "shortest":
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
        suffix = "" if settings.subset_mode == "teacher" else "_cand"
        teacher_ids = batch[f"prm_teacher_topk_indices{suffix}"][sample]
        teacher_log_probs = batch[f"prm_teacher_topk_log_probs{suffix}"][sample]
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
            position = (token,) if settings.subset_mode == "teacher" else (chosen[token], token)
            teacher = dict(zip(teacher_ids[position].tolist(), teacher_log_probs[position].tolist(), strict=True))
            student_ids = batch["topk_indices"][sample][token].tolist()
            ids = [index for index in student_ids if index in teacher]
            if ids:
                current = row[ids]
                weights = torch.softmax(current.detach(), dim=-1)
                gap = torch.tensor([teacher[index] for index in ids]) - current.detach()
                if settings.adv_diff_clip > 0:
                    gap = gap.clamp(-settings.adv_diff_clip, settings.adv_diff_clip)
                recorded = dict(zip(student_ids, batch["topk_log_probs"][sample][token].tolist(), strict=True))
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
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    expected_logits = student_logits(seed).requires_grad_(True)
    expected, expected_metrics = expected_loss(settings, args, batch, expected_logits)
    expected.backward()
    assert expected_logits.grad is not None
    logits = student_logits(seed).requires_grad_(True)
    reduce = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], None, False
    )
    loss, metrics = worker.openclawrl_loss(args, batch, logits, reduce)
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
    assert (metrics["w_rl"].item(), metrics["w_opd"].item()) == pytest.approx((settings.w_rl, settings.w_opd))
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
    assert metrics["hint_selection_mode_id"].item() == ("shortest", "token_optimal", "sequence_optimal").index(
        hint_selection
    )
    assert metrics["distill_subset_mode_id"].item() == ("student", "overlap", "teacher").index(subset_mode)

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
        ("teacher", "shortest", "prm_teacher_topk_indices", r"prm_teacher_topk_indices\)"),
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


@pytest.mark.integration
def test_teacher_candidates_score_once_and_restore_student_weights_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
        assert actor.active == "openclaw_teacher" and (actor.model["w"] == 1).all()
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
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    teacher_mod = importlib.import_module(module_name)
    try:
        actor = FakeActor()
        actor.args = Namespace(seq_length=32, max_tokens_per_gpu=64, rollout_temperature=1.0)
        actor.weights_backuper.backup("openclaw_teacher")
        actor.train_step(4.0)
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
            failure.setattr(teacher_mod, "forward_only", unavailable)
            with pytest.raises(OSError, match="forward failed"):
                teacher_mod.compute_openclaw_teacher_cands(actor, dict(rollout_data))
        assert actor.active == "actor" and (actor.model["w"] == 5).all()
        teacher_mod.compute_openclaw_teacher_cands(actor, rollout_data)
        assert actor.active == "actor" and (actor.model["w"] == 5).all()
        assert "teacher_tokens_cand" not in rollout_data
        assert calls == [6]
        assert [t.shape for t in rollout_data["prm_teacher_topk_log_probs_cand"]] == [(2, 1, 2), (1, 1, 2), (3, 2, 2)]
        assert [t.shape for t in rollout_data["prm_teacher_native_topk_indices_cand"]] == [
            (2, 1, 2),
            (1, 1, 2),
            (3, 2, 2),
        ]
    finally:
        sys.modules.pop(module_name, None)


@pytest.mark.property
def test_tied_rare_tokens_share_the_selected_mass_even_when_their_log_probs_are_large(worker: ModuleType) -> None:
    from reef.train.slime_backend.objectives.openclawrl.distillation import local_softmax

    # A likely token lies outside the selected subset. Two selected rare tokens have equal log probability.
    for count in range(1, 6):
        scores = torch.tensor([[0.0, *[-float(2**28)] * count]] * 2)
        mask = torch.tensor([[False, *[True] * count], [False] * (count + 1)])
        expected = torch.tensor([[0.0, *[1 / count] * count], [0.0] * (count + 1)])
        torch.testing.assert_close(local_softmax(scores, mask), expected)
