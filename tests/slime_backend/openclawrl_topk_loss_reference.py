# ruff: noqa: RUF019 — the loss as it was, style kept as-is
"""OpenClaw-RL's loss as one function: the reference of ``test_openclawrl_worker.py``.

This is the body that ``openclawrl_loss`` had in ``recipes/openclawrl/slime/objective.py``, before the worker module
(now ``reef/train/slime_backend/objectives/openclawrl/worker.py``) wrote the loss as steps and ``distillation.py``
took the distillation term.
The statements are unchanged. Two adaptations are mechanical: the kernel's names come from their new modules, and
the function imports Megatron and Slime's batch functions when it runs, so that a test can put CPU ones in place.
Remove this module, and the comparison, when the loss changes on purpose.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable

import torch
from slime.utils.ppo_utils import compute_approx_kl, compute_policy_loss

from reef.train.slime_backend.objectives.openclawrl.distillation import PPO_KL_CLAMP as _PPO_KL_CLAMP
from reef.train.slime_backend.objectives.openclawrl.distillation import opd_one_sample as _opd_one_sample
from reef.train.slime_backend.objectives.openclawrl.selection import select_teacher_topk


def reference_loss(
    args: Namespace,
    batch: dict,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The loss and the metrics of one micro-batch, as the one-function form computed them."""
    from megatron.core import mpu
    from slime.backends.megatron_utils.loss import get_log_probs_and_entropy, get_responses

    hint_selection = args.openclawrl_hint_selection
    subset_mode = args.openclawrl_subset_mode
    if hint_selection not in ("shortest", "token_optimal", "sequence_optimal"):
        raise ValueError(
            f"Unknown --openclawrl-hint-selection: {hint_selection!r}. Expected one of "
            "'shortest', 'token_optimal', 'sequence_optimal'."
        )
    if subset_mode not in ("student", "teacher", "overlap"):
        raise ValueError(
            f"Unknown --openclawrl-subset-mode: {subset_mode!r}. Expected one of 'student', 'teacher', 'overlap'."
        )

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]

    w_rl = float(args.openclawrl_w_rl)
    w_opd = float(args.openclawrl_w_opd)
    eps_lo = float(args.eps_clip)
    eps_hi = float(args.eps_clip_high)
    configured_diff_clip = float(args.openclawrl_adv_diff_clip)
    diff_clip = configured_diff_clip if configured_diff_clip > 0.0 else None
    entropy_coef = float(getattr(args, "entropy_coef", 0.0) or 0.0)
    need_entropy_for_loss = entropy_coef != 0.0

    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=need_entropy_for_loss,
    )
    new_log_probs = torch.cat(log_probs_and_entropy["log_probs"], dim=0)

    # Old-policy log-probs come from the Megatron old-actor recompute: for the
    # sampled-token GRPO branch, and for the OPD branch's ell_old on S^q, which
    # the pre-train hook gathers with the old actor's top-K (upstream semantics).

    grpo_pg_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    grpo_pg_clipfrac = torch.zeros((), device=logits.device, dtype=torch.float32)
    ppo_kl_mean_sampled = torch.zeros((), device=logits.device, dtype=torch.float32)
    if w_rl != 0.0:
        old_log_probs = torch.cat(batch["log_probs"], dim=0)
        # Match the OPD branch's verl-style guard before compute_policy_loss()
        # exponentiates the log-ratio. Without this, a deterministic outlier
        # batch can produce inf * 0 -> NaN for OPD-only / zero-advantage tokens.
        ppo_kl_sampled = (old_log_probs - new_log_probs).clamp(
            min=-_PPO_KL_CLAMP,
            max=_PPO_KL_CLAMP,
        )
        rl_advantages = torch.cat(batch["advantages"], dim=0)
        pg_loss_tokens, pg_clipfrac_tokens = compute_policy_loss(ppo_kl_sampled, rl_advantages, eps_lo, eps_hi)
        grpo_pg_loss = sum_of_sample_mean(pg_loss_tokens)
        grpo_pg_clipfrac = sum_of_sample_mean(pg_clipfrac_tokens)
        ppo_kl_mean_sampled = sum_of_sample_mean(ppo_kl_sampled)

    opd_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    opd_clipfrac_scalar = torch.zeros((), device=logits.device, dtype=torch.float32)
    teacher_student_logp_diff_mean: torch.Tensor | None = None
    capture_drift_mean: torch.Tensor | None = None
    subset_size_mean: torch.Tensor | None = None
    sel_overlap_mean: torch.Tensor | None = None
    sel_k_star_mean: torch.Tensor | None = None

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

    if w_opd != 0.0:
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

        tp_group = mpu.get_tensor_model_parallel_group()
        all_pg = []
        all_clip = []
        all_diff = []
        all_drift = []
        all_size = []
        all_overlap_sel = []
        all_k_star = []

        for i, (logits_chunk, _tokens_chunk) in enumerate(
            get_responses(
                logits,
                args=args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=total_lengths,
                response_lengths=response_lengths,
            )
        ):
            s_idx = student_topk_idx[i].to(device=logits_chunk.device, dtype=torch.long)
            s_lp = student_topk_lp[i].to(device=logits_chunk.device, dtype=torch.float32)
            R = logits_chunk.size(0)
            if s_idx.dim() != 2 or s_idx.size(0) != R:
                raise ValueError(f"student topk shape mismatch: s_idx={tuple(s_idx.shape)} vs R={R}")

            t_lp_any_i = teacher_topk_lp_any[i].to(device=logits_chunk.device, dtype=torch.float32)
            t_idx_any_i = teacher_topk_idx_any[i].to(device=logits_chunk.device, dtype=torch.long)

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

            pg_t, clip_t, diff_t, drift_t, valid_t = _opd_one_sample(
                logits_chunk,
                student_indices=s_idx,
                student_captured_lp=s_lp,
                teacher_indices=t_idx_sel,
                teacher_lp=t_lp_sel,
                eps_lo=eps_lo,
                eps_hi=eps_hi,
                diff_clip=diff_clip,
                tp_group=tp_group,
            )
            all_pg.append(pg_t)
            all_clip.append(clip_t)
            all_diff.append(diff_t)
            all_drift.append(drift_t)
            if torch.equal(s_idx, t_idx_sel):
                size_t = s_idx.new_full((s_idx.size(0),), s_idx.size(-1), dtype=torch.float32)
            else:
                eq = s_idx.unsqueeze(-1) == t_idx_sel.unsqueeze(-2)
                size_t = eq.any(dim=-1).float().sum(dim=-1)
            all_size.append(size_t * valid_t.float())
            all_overlap_sel.append(overlap_sel_per_token * valid_t.float())
            all_k_star.append(k_star_per_token.float() * valid_t.float())

        opd_pg_tokens = torch.cat(all_pg, dim=0)
        opd_clip_tokens = torch.cat(all_clip, dim=0)
        opd_diff_tokens = torch.cat(all_diff, dim=0)
        opd_drift_tokens = torch.cat(all_drift, dim=0)
        opd_size_tokens = torch.cat(all_size, dim=0)
        opd_overlap_sel_tokens = torch.cat(all_overlap_sel, dim=0)
        opd_k_star_tokens = torch.cat(all_k_star, dim=0)
        opd_loss = sum_of_sample_mean(opd_pg_tokens)
        opd_clipfrac_scalar = sum_of_sample_mean(opd_clip_tokens)
        teacher_student_logp_diff_mean = sum_of_sample_mean(opd_diff_tokens)
        capture_drift_mean = sum_of_sample_mean(opd_drift_tokens)
        subset_size_mean = sum_of_sample_mean(opd_size_tokens)
        sel_overlap_mean = sum_of_sample_mean(opd_overlap_sel_tokens)
        sel_k_star_mean = sum_of_sample_mean(opd_k_star_tokens)

    if need_entropy_for_loss:
        entropy = torch.cat(log_probs_and_entropy["entropy"], dim=0)
        entropy_loss = sum_of_sample_mean(entropy)
    else:
        entropy_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    loss = w_rl * grpo_pg_loss + w_opd * opd_loss
    if entropy_coef != 0.0:
        loss = loss - entropy_coef * entropy_loss

    kl_loss = torch.tensor(0.0, device=logits.device)
    kl_loss_coef = float(getattr(args, "kl_loss_coef", 0.0) or 0.0)
    if args.use_kl_loss and batch.get("ref_log_probs") is not None and kl_loss_coef != 0.0:
        ref_log_probs = torch.cat(batch["ref_log_probs"], dim=0)
        kl = compute_approx_kl(
            new_log_probs,
            ref_log_probs,
            kl_loss_type=args.kl_loss_type,
        )
        kl_loss = sum_of_sample_mean(kl)
        loss = loss + kl_loss_coef * kl_loss

    if new_log_probs.numel() == 0:
        loss = loss + 0 * logits.sum()

    train_rollout_logprob_abs_diff = None
    if "rollout_log_probs" in batch and batch["rollout_log_probs"]:
        rollout_lp = torch.cat(batch["rollout_log_probs"], dim=0)
        train_rollout_logprob_abs_diff = sum_of_sample_mean((new_log_probs.detach() - rollout_lp).abs())

    reported: dict[str, torch.Tensor] = {
        "loss": loss.clone().detach(),
        "grpo_pg_loss": grpo_pg_loss.clone().detach(),
        "opd_loss": opd_loss.clone().detach(),
        "entropy_loss": entropy_loss.clone().detach(),
        "grpo_pg_clipfrac": grpo_pg_clipfrac.clone().detach(),
        "opd_pg_clipfrac": opd_clipfrac_scalar.clone().detach(),
        "ppo_kl_sampled": ppo_kl_mean_sampled.clone().detach(),
        "w_rl": torch.tensor(w_rl, device=loss.device),
        "w_opd": torch.tensor(w_opd, device=loss.device),
    }
    if teacher_student_logp_diff_mean is not None:
        reported["opd_teacher_student_logp_topk_abs_mean"] = teacher_student_logp_diff_mean.clone().detach()
    if capture_drift_mean is not None:
        # How far the serving engine's top-K capture sits from this forward.
        # It no longer enters the surrogate; watching it is how we know what
        # reading it as ell_old used to cost.
        reported["opd_capture_vs_actor_logp_abs_mean"] = capture_drift_mean.clone().detach()
    if subset_size_mean is not None:
        reported["opd_subset_size"] = subset_size_mean.clone().detach()
    if sel_overlap_mean is not None:
        reported["sel_overlap_at_k_star"] = sel_overlap_mean.clone().detach()
    if sel_k_star_mean is not None:
        reported["sel_k_star_mean"] = sel_k_star_mean.clone().detach()
    if train_rollout_logprob_abs_diff is not None:
        reported["train_rollout_logprob_abs_diff"] = train_rollout_logprob_abs_diff.clone().detach()
    if args.use_kl_loss:
        reported["kl_loss"] = kl_loss.clone().detach()

    # Embed selection-mode / subset-mode tags as constant ints for wandb
    # grouping without needing the run config.
    mode_id = {"shortest": 0, "token_optimal": 1, "sequence_optimal": 2}[hint_selection]
    subset_id = {"student": 0, "overlap": 1, "teacher": 2}[subset_mode]
    reported["hint_selection_mode_id"] = torch.tensor(mode_id, device=loss.device)
    reported["distill_subset_mode_id"] = torch.tensor(subset_id, device=loss.device)

    return loss, reported
