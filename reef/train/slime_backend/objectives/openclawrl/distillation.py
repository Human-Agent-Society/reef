# ruff: noqa: RET504 — verbatim upstream kernel, style kept as-is
"""GPU workers: OpenClaw-RL's distillation term, the top-K surrogate toward the frozen teacher.

``openclawrl_loss`` (``worker.py``) calls ``distillation_term`` once for each micro-batch. For each sample the term
reads what ``openclawrl_actor_pre_train`` left in the batch:

- the student's top-K ids at each token of the reply (``S^q``), from the weights that the step starts from;
- for each teacher candidate, the frozen teacher's log-probabilities at those ids (``teacher.py``).

It selects one candidate for each token (``selection.py``). Then ``opd_one_sample`` computes a PPO-style surrogate
on the K ids: the advantage of an id is how much more probable the teacher makes it than the student does, weighted
by the student's own probability of the id.

The code is a port of Gen-Verse/OpenClaw-RL: the per-sample loop of ``openclaw_topk_select_loss.py``, and the
pure-tensor kernel that it imports from ``hint_opd_loss.py`` (``opd_one_sample``, masked log-sum-exp and softmax).
The tensor arithmetic is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from slime.utils.ppo_utils import compute_policy_loss

from reef.train.slime_backend.objectives.openclawrl.selection import select_teacher_topk
from reef.train.slime_backend.objectives.openclawrl.vocab_parallel import gather_student_raw_logits_at_indices
from reef.train.slime_backend.vocab_parallel import vocab_parallel_global_lse

NEG_INF = float("-inf")
# verl-style numerical guard on the log-ratio before exp(). Prevents
# exp(huge) NaNs on rare tail candidates early in training.
PPO_KL_CLAMP = 20.0


def local_lse(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Numerically-stable lse over the True positions of ``mask``.

    Both tensors are ``[R, K]``. Returns ``[R, 1]``. If the entire row's
    mask is all-False we return 0 (the row will be masked out downstream).
    """
    masked_vals = torch.where(mask, values, values.new_full((), NEG_INF))
    row_max = masked_vals.max(dim=-1, keepdim=True).values
    # If a row is all -inf (no valid k), replace its max with 0 so the
    # log/exp stays finite; the row's loss will be zeroed by row_valid.
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    shifted = masked_vals - row_max
    exped = torch.where(mask, shifted.exp(), torch.zeros_like(shifted))
    sum_exp = exped.sum(dim=-1, keepdim=True)
    sum_exp = torch.clamp(sum_exp, min=1e-30)
    return row_max + sum_exp.log()


def local_softmax(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Softmax over the True positions of ``mask``.

    Both tensors are ``[R, K]``. Returns ``[R, K]``: off-mask entries are 0
    and rows where the mask is all-False return all-zero (the row is
    masked out downstream by ``row_valid``).

    Used for the IS weight ``w_v = softmax(ell_old over S_t)``.
    """
    lse = local_lse(values, mask)  # [R, 1]
    out = (values - lse).exp()
    out = torch.where(mask, out, torch.zeros_like(out))
    return out


def opd_one_sample(
    logits_chunk: torch.Tensor,
    *,
    student_indices: torch.Tensor,  # [R, Kq] long, GLOBAL vocab ids
    student_captured_lp: torch.Tensor,  # [R, Kq] the pre-train hook's log-probs (monitor only)
    teacher_indices: torch.Tensor,  # [R, Kp] long
    teacher_lp: torch.Tensor,  # [R, Kp] log pi_T(v) for v in teacher_indices
    eps_lo: float,
    eps_hi: float,
    diff_clip: float | None,
    tp_group,
    student_new_raw: torch.Tensor | None = None,
    global_lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """verl-aligned top-K OPD surrogate for one sample.

    Pipeline (notation matches the file docstring):
        1. Build ``S_t = student_indices ∩ teacher_indices``, expressed as
           a [R, Kq] boolean mask aligned with ``student_indices``. For the
           ``student`` / ``teacher`` modes Kq == Kp and the two index lists
           are identical, so the mask is all-True.
        2. Pull GLOBAL teacher log-probs ``ell_T(v)`` at ``student_indices``
           via per-row index match. (The teacher gather pass already gave
           us global log pi_T values; we just reorder them.)
        3. Compute GLOBAL student-current log-probs:
              ``ell_cur(v) = raw_logits(v) - global_lse(raw_logits)``
           via the autograd-connected gather + global LSE helpers. Both
           halves contribute gradient to the student's logits.
        4. Detached IS weight on S_t:
              ``w_v = softmax(ell_old over S_t)``,    sum_v w_v = 1.
        5. Detached advantage (with optional magnitude clamp on the diff):
              ``diff_v = clamp(ell_T(v) - ell_old(v), -t, +t)`` (t = diff_clip,
              skipped when diff_clip is None),
              ``A_v   = diff_v * w_v``.
        6. PPO surrogate using the GLOBAL log-ratio:
              ``ppo_kl = ell_old - ell_cur``  (clamped for numerical safety),
              ``L_v    = max(-A_v * rho_v, -A_v * clip(rho_v, 1-eps_lo, 1+eps_hi))``
           via ``compute_policy_loss(ppo_kl, A)``.
        7. Per-token aggregation: SUM over S_t (NOT mean -- the IS weight
           already normalises within S_t, so summing concentrates gradient
           pressure on the high-w_v candidates without dividing it away).

    Returns:
        per_token_pg     [R]  OPD surrogate per token (sum over S_t)
        per_token_clip   [R]  fraction of S_t entries that hit the PPO clip
        per_token_diff   [R]  w-weighted |ell_T - ell_old| per token (monitor)
        row_valid        [R]  bool, True iff |S_t| >= 1
    """
    R = student_indices.size(0)
    if R == 0:
        z = student_indices.new_zeros((0,), dtype=torch.float32)
        b = student_indices.new_zeros((0,), dtype=torch.bool)
        return z, z, z, z, b

    # 1) Build the S_t mask on the student-indices axis.
    if student_indices is teacher_indices or torch.equal(student_indices, teacher_indices):
        # Fast path: student/teacher modes ship identical index sets.
        sub_mask = torch.ones_like(student_indices, dtype=torch.bool)
        eq = None  # not needed
    else:
        # eq: [R, Kq, Kp] booleans, at most one True per (r, k).
        eq = student_indices.unsqueeze(-1) == teacher_indices.unsqueeze(-2)
        sub_mask = eq.any(dim=-1)  # [R, Kq]
    row_valid = sub_mask.any(dim=-1)  # [R]
    mask_f = sub_mask.float()  # [R, Kq]

    # 2) Align teacher GLOBAL log-probs to student_indices ordering.
    if eq is None:
        teacher_lp_aligned = teacher_lp.float()
    else:
        # Weighted sum picks the unique matched teacher_lp per (r, k);
        # off-mask entries collapse to 0 (zeroed out by mask_f anyway).
        eq_f = eq.float()
        teacher_lp_aligned = (eq_f * teacher_lp.unsqueeze(-2).float()).sum(dim=-1)

    # 3) GLOBAL student-current log-probs at student_indices (autograd).
    #    raw_at_K - global_lse(raw)  =  log pi_theta(v).
    if student_new_raw is None:
        student_new_raw = gather_student_raw_logits_at_indices(logits_chunk, student_indices, tp_group).float()
    else:
        student_new_raw = student_new_raw.float()
    if global_lse is None:
        global_lse = vocab_parallel_global_lse(logits_chunk, tp_group)  # [R, 1]
    ell_cur = student_new_raw - global_lse  # [R, Kq]

    #    ell_old comes from THIS forward, detached — never from the serving
    #    engine's capture. Upstream asserts the same invariant
    #    (openclaw_topk_select_loss.py: "old log-probs come from the Megatron
    #    old_actor forward, NOT from rollout"), and with one optimizer step
    #    per rollout and no --keep-old-actor the old actor IS this actor, so
    #    this gather is that forward. It makes rho_v identically 1, putting
    #    the surrogate at its unclipped linear point where the whole teacher
    #    signal survives. Reading a cross-engine capture here instead leaves
    #    rho = exp(ell_cur_megatron - ell_old_sglang) ~ 1 +- drift, and
    #    compute_policy_loss's pessimistic max then zeroes the gradient
    #    exactly on the sign-matching side — the side carrying the teacher's
    #    instruction. ``validate_backend_args`` refuses the multi-step
    #    configurations where old and current diverge.
    ell_old = ell_cur.detach()  # [R, Kq]
    ell_T = teacher_lp_aligned  # [R, Kq]
    # Monitor only: how far the pre-train hook's log-probs sit from this
    # forward.
    capture_drift = (student_captured_lp.float() - ell_old).abs()  # [R, Kq]

    # 4) Detached IS weight w_v = softmax(ell_old | S_t).
    #    Built from ell_old alone, so the diff_clip below does NOT change w.
    w = local_softmax(ell_old, sub_mask).detach()  # [R, Kq]

    # 5) Detached advantage A_v = (ell_T - ell_old) * w_v.
    #    Optionally clamp the per-candidate teacher-vs-old log-ratio to
    #    [-diff_clip, +diff_clip]. Bounds advantage magnitude when the
    #    teacher and old student disagree wildly on a candidate (rare-token
    #    candidates, early training, cross-tokenizer distillation).
    diff = (ell_T - ell_old).detach()  # [R, Kq]
    if diff_clip is not None:
        diff = diff.clamp(min=-diff_clip, max=diff_clip)
    advantage = (diff * w).detach()  # [R, Kq]

    # 6) PPO surrogate with the GLOBAL log-ratio.
    #    compute_policy_loss expects ppo_kl = log(p_old / p_new) and returns
    #    -min(rho*A, clip(rho)*A), exactly our L_v.
    ppo_kl = (ell_old - ell_cur).clamp(min=-PPO_KL_CLAMP, max=PPO_KL_CLAMP)
    pg, clip = compute_policy_loss(ppo_kl, advantage, eps_lo, eps_hi)

    # 7) SUM over S_t (mask out non-subset entries).
    per_token_pg = (pg * mask_f).sum(dim=-1)  # [R]
    # clipfrac: fraction of S_t entries that were clipped (not summed).
    n_per_token = mask_f.sum(dim=-1).clamp(min=1.0)
    per_token_clip = (clip * mask_f).sum(dim=-1) / n_per_token  # [R]
    # diff monitor: w-weighted |ell_T - ell_old| -- matches the loss's
    # importance weighting so it's a calibrated "mean teacher gap" signal.
    per_token_diff = (diff.abs() * w).sum(dim=-1)  # [R]
    per_token_capture_drift = (capture_drift * w).sum(dim=-1)  # [R]

    # Zero rows with empty subset so they don't pollute the trajectory mean.
    row_valid_f = row_valid.float()
    return (
        per_token_pg * row_valid_f,
        per_token_clip * row_valid_f,
        per_token_diff * row_valid_f,
        per_token_capture_drift * row_valid_f,
        row_valid,
    )


@dataclass(frozen=True)
class DistillationTerm:
    """The distillation term of one micro-batch, and what the loss reports about it.

    Values: seven scalar tensors. Each is ``sum_of_sample_mean`` of one value for each token of the replies: the
    mean over the tokens of each sample, added over the samples. ``loss`` is the surrogate of ``opd_one_sample``.
    ``clip_fraction`` is the part of the K ids that hit the PPO clip. ``teacher_gap`` is the weighted absolute
    difference between the teacher's and the student's log-probabilities. ``capture_drift`` is the weighted
    absolute difference between the batch's ``topk_log_probs`` and the log-probabilities of this forward pass.
    ``subset_size`` is the number of ids that the student's and the teacher's sets share. ``selected_overlap`` is
    the overlap count of the selected candidate, and ``selected_candidate`` is its index.
    Purpose: ``distillation_term`` makes it. ``openclawrl_loss`` adds ``loss``, times ``w_opd``, to the loss and
    reports the other values.
    """

    loss: torch.Tensor
    clip_fraction: torch.Tensor
    teacher_gap: torch.Tensor
    capture_drift: torch.Tensor
    subset_size: torch.Tensor
    selected_overlap: torch.Tensor
    selected_candidate: torch.Tensor


def distillation_term(
    batch: dict,
    responses: Iterable[tuple[torch.Tensor, torch.Tensor]],
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    *,
    subset_mode: str,
    hint_selection: str,
    eps_lo: float,
    eps_hi: float,
    diff_clip: float | None,
    tp_group,
    global_lse: torch.Tensor | None = None,
) -> DistillationTerm:
    """The distillation term of one micro-batch.

    ``batch`` holds the top-K tensors of each sample. ``responses`` gives, for each sample in the order of the
    batch, the student's logits at the tokens of its reply (Slime's ``get_responses``). ``subset_mode`` and
    ``hint_selection`` are the validated options of the algorithm. ``eps_lo`` and ``eps_hi`` are the PPO clip
    bounds, and ``diff_clip`` bounds the teacher's advantage, or is None. ``tp_group`` is Megatron's
    tensor-parallel group. Raises ``RuntimeError`` when the batch lacks the tensors that the options need.
    """
    # 1. What the pre-train hook left in the batch: the student's top-K ids and log-probabilities (S^q), and the
    #    teacher's tensors.
    student_topk_lp = batch.get("topk_log_probs")
    student_topk_idx = batch.get("topk_indices")

    have_student = (
        student_topk_lp is not None
        and student_topk_idx is not None
        and len(student_topk_lp) > 0
        and len(student_topk_idx) > 0
    )

    # The teacher tensors are EITHER cand-suffixed (multi-cand path,
    # subset in {student, overlap}) OR plain single-cand (actor-side
    # collapsed, subset == teacher). Pick which side to read once.
    use_cand_keys = subset_mode != "teacher"
    if use_cand_keys:
        teacher_topk_lp_any = batch.get("prm_teacher_topk_log_probs_cand")
        teacher_topk_idx_any = batch.get("prm_teacher_topk_indices_cand")
        teacher_native_idx_cand = batch.get("prm_teacher_native_topk_indices_cand")
    else:
        teacher_topk_lp_any = batch.get("prm_teacher_topk_log_probs")
        teacher_topk_idx_any = batch.get("prm_teacher_topk_indices")
        teacher_native_idx_cand = None

    have_teacher = (
        teacher_topk_lp_any is not None
        and teacher_topk_idx_any is not None
        and len(teacher_topk_lp_any) > 0
        and len(teacher_topk_idx_any) > 0
    )

    step_spans_per_sample = batch.get("step_wise_step_token_spans")

    if not (have_student and have_teacher):
        cand_suffix = "_cand" if use_cand_keys else ""
        raise RuntimeError(
            "openclaw_topk_select_loss requires both student top-K "
            "(topk_log_probs / topk_indices) and the teacher top-K "
            f"(prm_teacher_topk_log_probs{cand_suffix} / "
            f"prm_teacher_topk_indices{cand_suffix}) in the batch. "
            "Confirm the pre-train hook computed the student top-K and "
            "the teacher pass filled the per-candidate teacher top-K tensors."
        )
    # Narrow the Optionals for the type checker; have_student/have_teacher
    # established this above.
    if student_topk_lp is None or student_topk_idx is None:
        raise RuntimeError("student top-K tensors disappeared after validation")
    if teacher_topk_lp_any is None or teacher_topk_idx_any is None:
        raise RuntimeError("teacher top-K tensors disappeared after validation")
    # Selection signal sanity for student/{token,sequence}_optimal.
    if (
        subset_mode == "student"
        and hint_selection != "shortest"
        and (teacher_native_idx_cand is None or len(teacher_native_idx_cand) == 0)
    ):
        raise RuntimeError(
            "subset_mode=student with --openclawrl-hint-selection in "
            "{token_optimal, sequence_optimal} requires "
            "prm_teacher_native_topk_indices_cand (the per-candidate "
            "selection signal) in the batch. Confirm slime's "
            "gather_at_indices multi-cand path is engaged. "
            "(shortest does not need it because k*=0 always.)"
        )

    prepared: list[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = []
    lengths: list[int] = []
    for i, (logits_chunk, _tokens_chunk) in enumerate(responses):
        s_idx = student_topk_idx[i].to(device=logits_chunk.device, dtype=torch.long)
        s_lp = student_topk_lp[i].to(device=logits_chunk.device, dtype=torch.float32)
        R = logits_chunk.size(0)
        if s_idx.dim() != 2 or s_idx.size(0) != R:
            raise ValueError(f"student topk shape mismatch: s_idx={tuple(s_idx.shape)} vs R={R}")

        t_lp_any_i = teacher_topk_lp_any[i].to(device=logits_chunk.device, dtype=torch.float32)
        t_idx_any_i = teacher_topk_idx_any[i].to(device=logits_chunk.device, dtype=torch.long)

        # 2. The token selection: of the sample's teacher candidates, the one whose distribution each token of
        #    the reply learns from, k*(t). ``hint_selection`` names the rule (``selection.py``).
        native_indices = (
            teacher_native_idx_cand[i]
            if subset_mode == "student" and hint_selection != "shortest" and teacher_native_idx_cand is not None
            else None
        )
        spans_i = (
            step_spans_per_sample[i]
            if use_cand_keys and step_spans_per_sample is not None and i < len(step_spans_per_sample)
            else None
        )
        t_idx_sel, t_lp_sel, overlap_sel_per_token, k_star_per_token = select_teacher_topk(
            s_idx,
            t_lp_any_i,
            t_idx_any_i,
            subset_mode=subset_mode,
            hint_selection=hint_selection,
            native_teacher_indices=native_indices,
            step_token_spans=spans_i,
        )
        prepared.append((logits_chunk, s_idx, s_lp, t_idx_sel, t_lp_sel, overlap_sel_per_token, k_star_per_token))
        lengths.append(R)

    batched_raw: list[torch.Tensor | None] = [None] * len(prepared)
    batched_lse: list[torch.Tensor | None] = [None] * len(prepared)
    if global_lse is not None and len(prepared) > 0:
        batched_lse = list(global_lse.split(lengths, dim=0))
    widths = {item[1].size(-1) for item in prepared}
    if prepared and len(widths) == 1 and sum(lengths) > 0:
        all_rows = torch.cat([item[0] for item in prepared], dim=0)
        all_s_idx = torch.cat([item[1] for item in prepared], dim=0)
        all_raw = gather_student_raw_logits_at_indices(all_rows, all_s_idx, tp_group)
        batched_raw = list(all_raw.split(lengths, dim=0))
        if global_lse is None:
            all_lse = vocab_parallel_global_lse(all_rows, tp_group)
            batched_lse = list(all_lse.split(lengths, dim=0))

    all_pg = []
    all_clip = []
    all_diff = []
    all_drift = []
    all_size = []
    all_overlap_sel = []
    all_k_star = []

    for (
        (logits_chunk, s_idx, s_lp, t_idx_sel, t_lp_sel, overlap_sel_per_token, k_star_per_token),
        raw_i,
        lse_i,
    ) in zip(prepared, batched_raw, batched_lse, strict=True):
        # 3. The surrogate at each token, between the student's log-probabilities of this forward pass and the
        #    selected teacher's, on the ids that both sets hold.
        pg_t, clip_t, diff_t, drift_t, valid_t = opd_one_sample(
            logits_chunk,
            student_indices=s_idx,
            student_captured_lp=s_lp,
            teacher_indices=t_idx_sel,
            teacher_lp=t_lp_sel,
            eps_lo=eps_lo,
            eps_hi=eps_hi,
            diff_clip=diff_clip,
            tp_group=tp_group,
            student_new_raw=raw_i,
            global_lse=lse_i,
        )
        all_pg.append(pg_t)
        all_clip.append(clip_t)
        all_diff.append(diff_t)
        all_drift.append(drift_t)
        if s_idx is t_idx_sel or torch.equal(s_idx, t_idx_sel):
            size_t = s_idx.new_full((s_idx.size(0),), s_idx.size(-1), dtype=torch.float32)
        else:
            eq = s_idx.unsqueeze(-1) == t_idx_sel.unsqueeze(-2)
            size_t = eq.any(dim=-1).float().sum(dim=-1)
        all_size.append(size_t * valid_t.float())
        all_overlap_sel.append(overlap_sel_per_token * valid_t.float())
        all_k_star.append(k_star_per_token.float() * valid_t.float())

    # 4. For each value, the mean over the tokens of each sample, added over the samples.
    opd_pg_tokens = torch.cat(all_pg, dim=0)
    opd_clip_tokens = torch.cat(all_clip, dim=0)
    opd_diff_tokens = torch.cat(all_diff, dim=0)
    opd_drift_tokens = torch.cat(all_drift, dim=0)
    opd_size_tokens = torch.cat(all_size, dim=0)
    opd_overlap_sel_tokens = torch.cat(all_overlap_sel, dim=0)
    opd_k_star_tokens = torch.cat(all_k_star, dim=0)
    return DistillationTerm(
        loss=sum_of_sample_mean(opd_pg_tokens),
        clip_fraction=sum_of_sample_mean(opd_clip_tokens),
        teacher_gap=sum_of_sample_mean(opd_diff_tokens),
        capture_drift=sum_of_sample_mean(opd_drift_tokens),
        subset_size=sum_of_sample_mean(opd_size_tokens),
        selected_overlap=sum_of_sample_mean(opd_overlap_sel_tokens),
        selected_candidate=sum_of_sample_mean(opd_k_star_tokens),
    )
